// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CuTe DSL AOT kernels: set selection ([`cute_select`]), the SM107 MXFP8 GEMM tactics ([`mx107`]), the BF16 dense GEMM
//! tactics ([`bf16`]), the chunked GDN prefill ([`gdn`]) and the `kf` prefill attention ([`kf`]), launched from their
//! raw cubins with parameter buffers built here from the bundle's forms and sets.
//!
//! Inputs (the CuTe DSL blobs of the kernel bundle):
//! - `cute/<form>.cubin`: one cubin per export form (`mx107_t<i>` / `mx107_n<i>`, `bf16_t<i>` / `bf16_n<i>`: GEMM
//!   tactic i with / without PDL; `gdn_fi1`, `gdn_fi2`; `kf_v<id>`). The device code does not depend on the SM count,
//!   so every set shares them.
//! - `cute/forms.json`: per form the launch constants of its CuTe DSL launcher: kernel name, parameter
//!   layout, block, cluster, dynamic smem, PDL value, load-time function attributes, and per TMA descriptor parameter
//!   the encode arguments other than address / dims / strides ([`FormDesc`]).
//! - `cute/sets.json`: per SM count the host constants ([`SetDesc`]): the exporting GPU's arch, MXFP8 and BF16 GEMM
//!   tactics and their persistent-grid caps (max_active_clusters x cluster size of the exporting board), GDN workspace
//!   bytes and grid caps, KF set constants and grids. sm_103a sets have no MXFP8 GEMM tactics;
//!   sets of another arch than the bundle's are ignored.
//!
//! A launch: load the cubin
//! (`cuLibraryLoadData`, context-independent), set the function attributes the export applies at load
//! (shared memory mode = oversized, max dynamic smem = the device's opt-in limit, non-portable cluster size; runtime
//! attribute numbers are translated to the driver's), and launch with exactly the attributes PDL (0 or 1), cluster
//! dimension, cooperative = 0, in that order, and one packed parameter buffer: pointers, extents, scalars, tile
//! counts, `fast_divmod` divisors and CUtensorMap descriptors encoded with `cuTensorMapEncodeTiled` (the driver's 128
//! bytes as returned: a CUtensorMap is opaque, the running driver owns its encoding). Padding bytes are zero.
//! `cute::check` (a test over captured launches) verifies that these parameters reproduce the CuTe DSL launcher's:
//! descriptors by their encode arguments, every other parameter byte for byte.
//!
//! Every family has the same shape: `load() -> Load` loads its modules once per process (a [`Loader`]; the outcome of
//! the first call sticks), `<Family>Args` holds one launch's device pointers ([`DevPtr`](crate::DevPtr)) and extents, and
//! `unsafe fn launch(op, tactic, &<Family>Args, stream) -> Result<()>` builds the parameter block and launches the
//! form; the tactic is the GEMM tactic index (mx107, bf16), the v_split (gdn) or the tactic id (kf). A form is one
//! exported kernel (one cubin, one forms.json entry); a tactic is what selection chooses, and names one form (gdn, kf)
//! or two (mx107, bf16: with and without PDL). "Form" means only that exported kernel.
use std::collections::HashMap;
use std::ffi::{c_int, CStr, CString};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, OnceLock};

use serde::Deserialize;

use crate::cubins::{ensure_context, set_kernel_attrs, FuncValue};
use crate::ffi::*;
use crate::launch::{launch_packed, param_layout, Dim3, LaunchAttr, LaunchConfig};
use crate::{Error, Result, Stream};

pub mod bf16;
#[cfg(test)]
mod check;
pub mod gdn;
pub mod kf;
pub mod mx107;

// ---- Public types ---------------------------------------------------------------------------------------------------

/// Run without the kernels (built without them, or allowed mismatch without a set).
pub const CUTE_NONE: c_int = -1;
/// No set for this SM count: the caller fails ([`Load::NoSet`]).
pub const CUTE_UNKNOWN_SM: c_int = -2;

/// Outcome of loading the modules of a kernel family (cached by its [`Loader`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Load {
    /// Loaded, or nothing to load (no set for this build / device: the caller runs without these kernels).
    Ok,
    /// No set for this SM count ([`CUTE_UNKNOWN_SM`]).
    NoSet,
    /// A module of the set (or a driver call of the loader) failed with this CUresult.
    Failed(CUresult),
}

/// The error of a family without a set for this GPU.
const NO_SET: &str = "no CuTe DSL kernel set for this GPU's SM count";

impl Load {
    /// `op`'s result: [`Load::NoSet`] is unsupported, [`Load::Failed`] a CUDA error with its code.
    pub(crate) fn result(self, op: &'static str) -> Result<()> {
        match self {
            Load::Ok => Ok(()),
            Load::NoSet => Err(Error::unsupported(op, NO_SET)),
            Load::Failed(code) => Err(Error::cuda(op, code)),
        }
    }
}

/// One family's loaded state: `load` runs once per process (concurrent first callers wait for it) and every later
/// call returns its outcome. (A `OnceLock`, not a `LazyLock`: [`get`](Self::get) must not load.)
pub(crate) struct Loader<T>(OnceLock<(Load, Option<T>)>);

impl<T> Loader<T> {
    pub(crate) const fn new() -> Self {
        Loader(OnceLock::new())
    }

    /// The outcome of the first call's `load` (which runs only then): its status and, when it loaded kernels, the
    /// family's state.
    pub(crate) fn load(&self, load: impl FnOnce() -> (Load, Option<T>)) -> Load {
        self.0.get_or_init(load).0
    }

    /// The family's state after a load that loaded kernels.
    pub(crate) fn get(&self) -> Option<&T> {
        self.0.get()?.1.as_ref()
    }
}

// ---- Kernel parameters ----------------------------------------------------------------------------------------------

/// Encode arguments of one CUtensorMap parameter other than address, dims and strides (forms.json).
#[derive(Deserialize, Clone, Debug, PartialEq)]
pub(crate) struct TmaDesc {
    pub param: usize,
    pub rank: usize,
    /// CUtensorMapDataType.
    pub dtype: c_int,
    pub interleave: c_int,
    pub swizzle: c_int,
    pub l2: c_int,
    pub oob: c_int,
    #[serde(rename = "box")]
    pub box_dim: Vec<u32>,
    pub estr: Vec<u32>,
}

/// The arguments of one `cuTensorMapEncodeTiled` call ([`ParamBuf::tma`] records them for `cute::check`).
#[cfg(test)]
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EncodeArgs {
    pub dtype: c_int,
    pub rank: usize,
    pub addr: u64,
    pub dims: Vec<u64>,
    /// Byte strides of dims[1..].
    pub strides: Vec<u64>,
    pub box_dim: Vec<u32>,
    pub estr: Vec<u32>,
    pub interleave: c_int,
    pub swizzle: c_int,
    pub l2: c_int,
    pub oob: c_int,
}

/// GEMM tactic of a `mx107_*` form (the bundle's forms.json): mma_tiler_mn, cluster_shape_mn, swap_ab,
/// mma_inst_shape_m.
#[derive(Deserialize, Clone, Debug)]
pub(crate) struct GemmTactic {
    pub tile_m: i64,
    pub tile_n: i64,
    pub cluster_m: i64,
    pub cluster_n: i64,
    pub inst_m: i64,
    pub swap: bool,
}

/// GEMM tactic of a `bf16_*` form (the bundle's forms.json): mma_tiler_mn, cluster_shape_mn, use_2cta_instrs, swap_ab,
/// raster order ("m" / "n"), split_k (the CTAs of one output tile, consecutive in z within a cluster).
#[derive(Deserialize, Clone, Debug)]
pub(crate) struct Bf16Tactic {
    pub tile_m: i64,
    pub tile_n: i64,
    pub cluster_m: i64,
    pub cluster_n: i64,
    pub two_cta: bool,
    pub swap: bool,
    pub raster: String,
    pub split_k: i64,
}

/// Launch constants of one export form (forms.json).
#[derive(Deserialize, Clone, Debug)]
pub(crate) struct FormDesc {
    pub kernel: String,
    /// (offset, size) of every kernel parameter (cuKernelGetParamInfo of the export).
    pub params: Vec<(usize, usize)>,
    pub block: Dim3,
    pub cluster: Dim3,
    pub smem: u32,
    pub pdl: c_int,
    pub cooperative: c_int,
    /// cudaFuncSetAttribute / cudaKernelSetAttributeForDevice calls of the export's load (runtime attribute numbers).
    pub load_attrs: Vec<(c_int, c_int)>,
    pub tma: Vec<TmaDesc>,
    #[serde(default)]
    pub gemm: Option<GemmTactic>,
    #[serde(default)]
    pub bf16: Option<Bf16Tactic>,
}

impl FormDesc {
    /// Bytes of the parameter block.
    pub fn total(&self) -> usize {
        self.params.iter().map(|&(o, s)| o + s).max().unwrap_or(0)
    }
}

#[derive(Deserialize, Clone, Debug)]
pub(crate) struct GemmSetTactic {
    pub name: String,
    /// Forms of the PDL and the non-PDL launch.
    pub t: String,
    pub n: String,
    /// Persistent-grid cap: max_active_clusters (export-time HardwareInfo) x cluster size.
    pub max_ctas: i64,
}

#[derive(Deserialize, Clone, Debug)]
pub(crate) struct GdnSet {
    pub ws_bytes: usize,
    /// Persistent-grid cap per v_split ("1", "2"): the export's num_sm.
    pub grid_cap: HashMap<String, u32>,
}

/// One KF tactic of a set (sets.json `kf.variants`).
#[derive(Deserialize, Clone, Debug)]
pub(crate) struct KfSetTactic {
    /// The tactic id the planner selects.
    pub id: i32,
    pub form: String,
    /// The export's persistent grid (sms, or (sms / 2) * 2 for the clustered modes).
    pub grid: u32,
}

/// KF constants of a set (sets.json `kf`); no tactics (or no `kf` object): KF unavailable.
#[derive(Deserialize, Clone, Debug, Default)]
#[serde(default)]
pub(crate) struct KfSet {
    /// Persistent CTAs the tactics were compiled for (the planner's `sms`).
    #[serde(rename = "nsm")]
    pub sms: i32,
    /// The compiled page-table row stride.
    #[serde(rename = "maxp")]
    pub page_table_stride: i64,
    /// Most partial slots of a plan.
    #[serde(rename = "nslot_cap")]
    pub max_slots: i64,
    /// Rows of one partial slot.
    #[serde(rename = "mrow")]
    pub slot_rows: i64,
    #[serde(rename = "variants")]
    pub tactics: Vec<KfSetTactic>,
}

/// Host constants of the set of one SM count (sets.json).
#[derive(Deserialize, Clone, Debug)]
pub(crate) struct SetDesc {
    /// The exporting GPU's arch ("sm_107a" / "sm_103a"); sets of another arch than the bundle's are dropped at load.
    #[serde(default)]
    pub arch: Option<String>,
    pub nsm: c_int,
    #[serde(default)]
    pub gemm: Vec<GemmSetTactic>,
    pub bf16: Vec<GemmSetTactic>,
    pub gdn: GdnSet,
    #[serde(default)]
    pub kf: KfSet,
}

/// A loaded form: its kernel handle (context-independent CUkernel).
#[derive(Clone, Copy)]
pub(crate) struct Kern(pub CUkernel);
// SAFETY: a CUkernel is a context-independent driver handle, usable from any thread.
unsafe impl Send for Kern {}
unsafe impl Sync for Kern {}

pub(crate) struct Cute {
    pub forms: HashMap<String, FormDesc>,
    pub sets: Vec<SetDesc>,
    loaded: HashMap<String, OnceLock<std::result::Result<Kern, CUresult>>>,
}

/// The embedded manifests (empty when the build has no CuTe DSL blobs: every family then reports itself
/// unavailable).
pub(crate) static CUTE: LazyLock<Cute> = LazyLock::new(|| {
    let empty = || Cute {
        forms: HashMap::new(),
        sets: Vec::new(),
        loaded: HashMap::new(),
    };
    if crate::blobs::blob("cute/sets.json").is_none() {
        return empty();
    }
    let parsed = crate::blobs::json::<HashMap<String, FormDesc>>("cute/forms.json")
        .and_then(|f| crate::blobs::json::<Vec<SetDesc>>("cute/sets.json").map(|s| (f, s)));
    match parsed {
        Ok((forms, mut sets)) => {
            let arch = format!("sm_{}", crate::cubins::BUNDLE_ARCH);
            sets.retain(|s| s.arch.as_ref().is_none_or(|a| *a == arch));
            let loaded = forms.keys().map(|k| (k.clone(), OnceLock::new())).collect();
            Cute { forms, sets, loaded }
        }
        Err(e) => {
            eprintln!("q36k: CuTe DSL manifests unusable ({e}): running without these kernels");
            empty()
        }
    }
});

impl Cute {
    pub fn nsm_list(&self) -> Vec<c_int> {
        self.sets.iter().map(|s| s.nsm).collect()
    }

    pub fn form(&self, name: &str) -> Option<&FormDesc> {
        self.forms.get(name)
    }

    /// Load form `name` (once): its cubin, kernel, parameter-layout check and load-time attributes on every device.
    /// Not during stream capture.
    pub fn load(&self, name: &str) -> std::result::Result<Kern, CUresult> {
        let cell = self.loaded.get(name).ok_or(CUDA_ERROR_NOT_FOUND)?;
        *cell.get_or_init(|| unsafe { load_form(name, &self.forms[name]) })
    }

    /// The kernel of form `name` if it was loaded ([`load`](Self::load)).
    pub fn loaded(&self, name: &str) -> Option<Kern> {
        self.loaded.get(name)?.get()?.ok()
    }
}

/// Largest parameter block of the exports (KF 2-CTA forms: 1196 B) with room to spare.
pub(crate) const PARAM_MAX: usize = 2048;

/// One kernel parameter block, 128-byte aligned (CUtensorMap members), zero-initialized.
#[repr(C, align(128))]
pub(crate) struct ParamBuf {
    pub b: [u8; PARAM_MAX],
    pub len: usize,
    /// (parameter offset, arguments) of every `cuTensorMapEncodeTiled` call that filled a descriptor.
    #[cfg(test)]
    pub encoded: Vec<(usize, EncodeArgs)>,
}

impl ParamBuf {
    pub fn new(d: &FormDesc) -> Self {
        let len = d.total();
        assert!(len <= PARAM_MAX, "CuTe DSL parameter block of {len} bytes");
        ParamBuf {
            b: [0; PARAM_MAX],
            len,
            #[cfg(test)]
            encoded: Vec::new(),
        }
    }
    pub fn bytes(&self) -> &[u8] {
        &self.b[..self.len]
    }
    pub fn put(&mut self, off: usize, v: &[u8]) {
        self.b[off..off + v.len()].copy_from_slice(v);
    }
    pub fn i32(&mut self, off: usize, v: i32) {
        self.put(off, &v.to_le_bytes());
    }
    pub fn u64(&mut self, off: usize, v: u64) {
        self.put(off, &v.to_le_bytes());
    }
    pub fn f32(&mut self, off: usize, v: f32) {
        self.put(off, &v.to_le_bytes());
    }
    /// A tensor view with one dynamic extent: {pointer, i32 extent, 4 pad bytes}.
    pub fn view(&mut self, off: usize, ptr: u64, extent: i32) {
        self.u64(off, ptr);
        self.i32(off + 8, extent);
    }
    /// cute.fast_divmod.create_divisor (12 bytes): {i32 d, u32 multiplier, u8 shift1, u8 shift2, 2 pad bytes} with
    /// l = ceil(log2 d), multiplier = floor(2^32 (2^l - d) / d) + 1, shift1 = min(l, 1), shift2 = max(l - 1, 0).
    pub fn fast_divmod(&mut self, off: usize, d: i32) {
        let d64 = d.max(1) as u64;
        let mut l = 0u32;
        while (1u64 << l) < d64 {
            l += 1;
        }
        let m = (((1u64 << 32) * ((1u64 << l) - d64)) / d64 + 1) as u32;
        self.i32(off, d);
        self.put(off + 4, &m.to_le_bytes());
        self.put(off + 8, &[l.min(1) as u8, l.saturating_sub(1) as u8]);
    }
    /// A CUtensorMap parameter: `cuTensorMapEncodeTiled` with the form's constants and this call's address, dims and
    /// byte strides (dims[1..]); the driver's descriptor is stored unmodified.
    pub fn tma(&mut self, off: usize, t: &TmaDesc, addr: u64, dims: &[u64], strides: &[u64]) -> Result<(), CUresult> {
        if dims.len() != t.rank || strides.len() + 1 != t.rank || t.box_dim.len() != t.rank {
            return Err(CUDA_ERROR_INVALID_VALUE);
        }
        let mut m = CUtensorMap::default();
        let r = unsafe {
            cuTensorMapEncodeTiled(
                &mut m,
                t.dtype,
                t.rank as u32,
                addr as *mut _,
                dims.as_ptr(),
                strides.as_ptr(),
                t.box_dim.as_ptr(),
                t.estr.as_ptr(),
                t.interleave,
                t.swizzle,
                t.l2,
                t.oob,
            )
        };
        if r != CUDA_SUCCESS {
            return Err(r);
        }
        for (i, q) in m.opaque.iter().enumerate() {
            self.put(off + i * 8, &q.to_le_bytes());
        }
        #[cfg(test)]
        self.encoded.push((
            off,
            EncodeArgs {
                dtype: t.dtype,
                rank: t.rank,
                addr,
                dims: dims.to_vec(),
                strides: strides.to_vec(),
                box_dim: t.box_dim.clone(),
                estr: t.estr.clone(),
                interleave: t.interleave,
                swizzle: t.swizzle,
                l2: t.l2,
                oob: t.oob,
            },
        ));
        Ok(())
    }
}

// ---- Tactics --------------------------------------------------------------------------------------------------------

/// Index into `nsm` of the set for the current device: the one with its SM count; else, with
/// Q36_ALLOW_SM_MISMATCH=1, the largest with fewer SMs ([`CUTE_NONE`] if there is none); else [`CUTE_UNKNOWN_SM`].
/// [`CUTE_NONE`] for an empty list. A mismatch is reported on stderr once per process.
pub fn cute_select(nsm: &[c_int]) -> c_int {
    static REPORTED: AtomicBool = AtomicBool::new(false);
    if nsm.is_empty() {
        return CUTE_NONE;
    }
    let Ok(sms) = crate::common::sm_count() else {
        return CUTE_UNKNOWN_SM;
    };
    let allow = std::env::var_os("Q36_ALLOW_SM_MISMATCH").is_some_and(|v| v == "1");
    select(nsm, sms, allow, &REPORTED)
}

/// [`cute_select`] over the embedded sets, chosen once per process (no module load).
static PICK: LazyLock<c_int> = LazyLock::new(|| cute_select(&CUTE.nsm_list()));

/// Index into `CUTE.sets` of the set for the current device ([`PICK`]); None without one.
pub(crate) fn device_set() -> Option<usize> {
    usize::try_from(*PICK).ok()
}

/// No set for this SM count ([`CUTE_UNKNOWN_SM`] from [`PICK`]).
pub(crate) fn unknown_sm() -> bool {
    *PICK == CUTE_UNKNOWN_SM
}

/// cute_select for a given device SM count (`reported`: the once-per-process flag of the stderr message).
pub(crate) fn select(nsm: &[c_int], sms: c_int, allow: bool, reported: &AtomicBool) -> c_int {
    if nsm.is_empty() {
        return CUTE_NONE;
    }
    let mut below = CUTE_NONE;
    for (i, &n) in nsm.iter().enumerate() {
        if n == sms {
            return i as c_int;
        }
        if n < sms && (below == CUTE_NONE || n > nsm[below as usize]) {
            below = i as c_int;
        }
    }
    if !reported.swap(true, Ordering::Relaxed) {
        let have = nsm.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", ");
        if !allow {
            eprintln!(
                "q36k: this build has CuTe DSL kernel sets for {have} SMs, the GPU has {sms}: no set matches this \
                 GPU's SM count; set Q36_ALLOW_SM_MISMATCH=1 to run with the largest smaller set"
            );
        } else if below == CUTE_NONE {
            eprintln!("q36k: no CuTe DSL kernel set for <= {sms} SMs (have {have}): running without these kernels");
        } else {
            eprintln!(
                "q36k: GPU has {sms} SMs, no CuTe DSL kernel set for it (have {have}); using the {}-SM set \
                 (Q36_ALLOW_SM_MISMATCH=1; the CuTe DSL GEMM tactics stay off)",
                nsm[below as usize]
            );
        }
    }
    if allow {
        below
    } else {
        CUTE_UNKNOWN_SM
    }
}

/// The names of the GEMM tactics `tactics` selects, in the first set (every set has the same tactic list).
pub(crate) fn tactic_names(tactics: fn(&SetDesc) -> &[GemmSetTactic]) -> Vec<CString> {
    CUTE.sets
        .first()
        .map(|s| {
            tactics(s)
                .iter()
                .map(|t| CString::new(t.name.as_str()).unwrap())
                .collect()
        })
        .unwrap_or_default()
}

/// Name `i` of `names`; None if out of range.
pub(crate) fn tactic_name(names: &'static [CString], i: c_int) -> Option<&'static CStr> {
    usize::try_from(i).ok().and_then(|i| names.get(i)).map(|s| s.as_c_str())
}

/// The form of GEMM tactic `t` (kernels `kerns` as [`load_gemm_forms`] returns them) to launch: the PDL form when
/// [`crate::pdl_enabled`], else the plain one.
pub(crate) fn gemm_form(t: &GemmSetTactic, kerns: (Kern, Kern)) -> (Kern, &'static FormDesc) {
    if crate::pdl_enabled() {
        (kerns.0, &CUTE.forms[&t.t])
    } else {
        (kerns.1, &CUTE.forms[&t.n])
    }
}

// ---- Operations -----------------------------------------------------------------------------------------------------

/// Load the PDL and the non-PDL form of every GEMM tactic of a set: (PDL kernel, plain kernel) per tactic, or the
/// first failing load's CUresult.
pub(crate) fn load_gemm_forms(tactics: &[GemmSetTactic]) -> std::result::Result<Vec<(Kern, Kern)>, CUresult> {
    tactics
        .iter()
        .map(|t| Ok((CUTE.load(&t.t)?, CUTE.load(&t.n)?)))
        .collect()
}

/// Driver function attributes for the export's load-time runtime calls: runtime cudaFuncAttribute numbers equal the
/// driver's up to 15; cudaFuncAttributeSharedMemoryMode (16) is CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE (17); the max
/// dynamic smem value the export computes is the device's opt-in limit (cudaDevAttrMaxSharedMemoryPerBlockOptin).
pub(crate) fn driver_attrs(load_attrs: &[(c_int, c_int)]) -> Result<Vec<(c_int, FuncValue)>, String> {
    load_attrs
        .iter()
        .map(|&(a, v)| match a {
            8 => Ok((
                CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                FuncValue::DeviceSmemOptin,
            )),
            16 => Ok((CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE, FuncValue::Const(v))),
            9..=15 => Ok((a, FuncValue::Const(v))),
            _ => Err(format!("unsupported load-time function attribute {a} = {v}")),
        })
        .collect()
}

unsafe fn load_form(name: &str, d: &FormDesc) -> Result<Kern, CUresult> {
    ensure_context()?;
    let cubin = crate::blobs::blob(&format!("cute/{name}.cubin")).ok_or(CUDA_ERROR_NOT_FOUND)?;
    let mut lib = std::ptr::null_mut();
    let r = cuLibraryLoadData(
        &mut lib,
        cubin.as_ptr().cast(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        0,
    );
    if r != CUDA_SUCCESS {
        return Err(r);
    }
    let kname = CString::new(d.kernel.as_str()).map_err(|_| CUDA_ERROR_INVALID_VALUE)?;
    let mut k = std::ptr::null_mut();
    let r = cuLibraryGetKernel(&mut k, lib, kname.as_ptr());
    if r != CUDA_SUCCESS {
        return Err(r);
    }
    if param_layout(k)? != d.params {
        eprintln!("q36k: CuTe DSL form {name}: kernel parameter layout differs from its manifest");
        return Err(CUDA_ERROR_INVALID_VALUE);
    }
    let attrs = driver_attrs(&d.load_attrs).map_err(|e| {
        eprintln!("q36k: CuTe DSL form {name}: {e}");
        CUDA_ERROR_INVALID_VALUE
    })?;
    set_kernel_attrs(k, &attrs)?;
    // The export's load (cuda_load_to_device) applies its attributes with cudaFuncSetAttribute, which loads the kernel
    // into the current context; load it here too, so that its first launch (possibly inside a CUDA-graph capture)
    // does not.
    let mut f = std::ptr::null_mut();
    let r = cuKernelGetFunction(&mut f, k);
    if r != CUDA_SUCCESS {
        return Err(r);
    }
    let r = cuFuncLoad(f);
    if r != CUDA_SUCCESS {
        return Err(r);
    }
    Ok(Kern(k))
}

// ---- Launchers ------------------------------------------------------------------------------------------------------

/// Launch a form as `op`: the export's launch configuration (block, dynamic smem, attributes PDL / cluster /
/// cooperative in the CuTe DSL launcher's order) with grid `grid` and parameter block `p`.
///
/// # Safety
/// The device pointers in `p` are valid for the launch in the current context, and `stream` is a valid stream of
/// that context.
pub(crate) unsafe fn launch_form(
    op: &'static str,
    k: Kern,
    d: &FormDesc,
    grid: Dim3,
    p: &ParamBuf,
    stream: Stream,
) -> Result<()> {
    let cfg = LaunchConfig::pdl_if(d.pdl != 0, grid, d.block, d.smem, stream)
        .with(LaunchAttr::ClusterDim(d.cluster))
        .with(LaunchAttr::Cooperative(d.cooperative != 0));
    crate::common::cuda(op, launch_packed(k.0, &cfg, p.bytes()))
}

// ---- Tests ----------------------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// cute_select semantics for present / absent SM counts, with and without
    /// Q36_ALLOW_SM_MISMATCH.
    #[test]
    fn select_semantics() {
        let r = AtomicBool::new(false);
        assert_eq!(select(&[], 120, false, &r), CUTE_NONE);
        assert_eq!(select(&[100, 110, 120], 120, false, &r), 2);
        assert_eq!(select(&[120, 100], 100, true, &r), 1);
        // absent: unknown without the switch, the largest smaller set with it, none if no smaller set
        assert_eq!(select(&[100, 110, 120], 115, false, &r), CUTE_UNKNOWN_SM);
        assert_eq!(select(&[100, 120, 110], 115, true, &r), 2);
        assert_eq!(select(&[110, 100], 130, true, &r), 0);
        assert_eq!(select(&[110, 120], 100, true, &r), CUTE_NONE);
        assert_eq!(select(&[110, 120], 100, false, &r), CUTE_UNKNOWN_SM);
    }

    #[test]
    fn fast_divmod_encoding() {
        // (d, multiplier, shift1, shift2) as captured from the CuTe DSL launchers
        for (d, m, s1, s2) in [
            (1, 1, 0, 0),
            (2, 1, 1, 0),
            (3, 1431655766u32, 1, 1),
            (4, 1, 1, 1),
            (16, 1, 1, 3),
        ] {
            let d0 = FormDesc {
                kernel: String::new(),
                params: vec![(0, 12)],
                block: [1, 1, 1],
                cluster: [1, 1, 1],
                smem: 0,
                pdl: 0,
                cooperative: 0,
                load_attrs: vec![],
                tma: vec![],
                gemm: None,
                bf16: None,
            };
            let mut p = ParamBuf::new(&d0);
            p.fast_divmod(0, d);
            assert_eq!(&p.b[..4], &d.to_le_bytes());
            assert_eq!(&p.b[4..8], &m.to_le_bytes(), "d {d}");
            assert_eq!(&p.b[8..10], &[s1, s2], "d {d}");
        }
    }
}
