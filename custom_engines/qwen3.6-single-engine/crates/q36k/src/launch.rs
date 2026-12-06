// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kernel launches: `cuLaunchKernelEx` with an explicit [`LaunchConfig`] (grid, block, dynamic smem, stream, and up to
//! [`MAX_ATTRS`] launch attributes).
//!
//! - [`LaunchConfig::pdl`]: exactly one attribute,
//!   programmatic-stream-serialization, with value [`pdl_enabled`](crate::pdl_enabled) (also 0 when off: the
//!   attribute is always present). [`LaunchConfig::add`] appends further attributes (cluster dims, ...).
//! - [`LaunchConfig::plain`] has no attributes: a `<<<grid, block, smem, stream>>>` launch.
//! - [`LaunchAttr`] covers every launch attribute the kernels (and the vendored runners) need: PDL, cluster dimension,
//!   preferred cluster dimension, cluster scheduling policy, cooperative, programmatic event, launch completion event,
//!   priority, shared memory mode, preferred shared memory carveout; [`LaunchAttr::Raw`] for any other.
//!
//! Own kernels: `launch!(kernel, &cfg; a, b, c)` takes local variables (identifiers, so the pointers stay valid during
//! the call) whose Rust types must have the size of the kernel's parameter types: `kernelParams[i]` points at
//! parameter i. The sizes are declared per kernel in kernels/*.tsv, which build.rs and the load check against the
//! cubins' parameter tables (a bundle of another version fails there, not at a launch); debug builds also check each
//! launch's argument sizes against that declaration. An own kernel whose one parameter is a by-value struct:
//! [`launch_struct`]. Kernels of foreign cubins (CUfunction / CUkernel from cuModuleLoadData / cuLibraryLoadData):
//! [`launch_raw`] / [`launch_packed`]. Nothing else calls `cuLaunchKernelEx`.
use std::ffi::{c_int, c_uint, c_void};

use crate::cubins::{ensure_context, kernels, Kernel, KERNELS};
use crate::ffi::*;
use crate::Stream;

/// dim3(x, y, z).
pub type Dim3 = [u32; 3];

pub fn dim1(x: u32) -> Dim3 {
    [x, 1, 1]
}

/// Most attributes one launch carries (the trtllm-gen launchers set up to 5).
pub const MAX_ATTRS: usize = 8;

/// One `cuLaunchKernelEx` launch attribute.
#[derive(Clone, Copy)]
pub enum LaunchAttr {
    /// CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION (PDL); [`LaunchConfig::pdl`] sets it from the q36k switch.
    ProgrammaticStreamSerialization(bool),
    /// CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION (cudaLaunchAttributeClusterDimension).
    ClusterDim(Dim3),
    /// CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION.
    PreferredClusterDim(Dim3),
    /// CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE (CU_CLUSTER_SCHEDULING_POLICY_*).
    ClusterSchedulingPolicy(c_int),
    /// CU_LAUNCH_ATTRIBUTE_COOPERATIVE (cudaLaunchAttributeCooperative).
    Cooperative(bool),
    /// CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT.
    ProgrammaticEvent {
        event: CUevent,
        flags: c_int,
        trigger_at_block_start: bool,
    },
    /// CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT.
    LaunchCompletionEvent { event: CUevent, flags: c_int },
    /// CU_LAUNCH_ATTRIBUTE_PRIORITY.
    Priority(c_int),
    /// CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE (CU_SHARED_MEMORY_MODE_*, e.g. ALLOW_OVERSIZED_SHARED_MEMORY).
    SharedMemoryMode(c_int),
    /// CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT.
    PreferredSharedMemoryCarveout(c_uint),
    /// Any other attribute: id and its raw 64-byte value.
    Raw(c_int, CUlaunchAttributeValue),
}

impl LaunchAttr {
    fn encode(self) -> CUlaunchAttribute {
        let mut v = CUlaunchAttributeValue { pad: [0; 64] };
        let id = match self {
            LaunchAttr::ProgrammaticStreamSerialization(on) => {
                v.int_ = c_int::from(on);
                CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            }
            LaunchAttr::ClusterDim(d) => {
                v.dim = d;
                CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            }
            LaunchAttr::PreferredClusterDim(d) => {
                v.dim = d;
                CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION
            }
            LaunchAttr::ClusterSchedulingPolicy(p) => {
                v.int_ = p;
                CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
            }
            LaunchAttr::Cooperative(on) => {
                v.int_ = c_int::from(on);
                CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            }
            LaunchAttr::ProgrammaticEvent {
                event,
                flags,
                trigger_at_block_start,
            } => {
                v.event = CUlaunchEventValue {
                    event,
                    flags,
                    trigger_at_block_start: c_int::from(trigger_at_block_start),
                };
                CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_EVENT
            }
            LaunchAttr::LaunchCompletionEvent { event, flags } => {
                v.event = CUlaunchEventValue {
                    event,
                    flags,
                    trigger_at_block_start: 0,
                };
                CU_LAUNCH_ATTRIBUTE_LAUNCH_COMPLETION_EVENT
            }
            LaunchAttr::Priority(p) => {
                v.int_ = p;
                CU_LAUNCH_ATTRIBUTE_PRIORITY
            }
            LaunchAttr::SharedMemoryMode(m) => {
                v.int_ = m;
                CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE
            }
            LaunchAttr::PreferredSharedMemoryCarveout(c) => {
                v.uint_ = c;
                CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
            }
            LaunchAttr::Raw(id, raw) => {
                v = raw;
                id
            }
        };
        CUlaunchAttribute {
            id,
            pad: [0; 4],
            value: v,
        }
    }
}

/// Grid, block, dynamic shared memory, stream and launch attributes of one launch (`CUlaunchConfig` + attributes).
#[derive(Clone, Copy)]
pub struct LaunchConfig {
    pub grid: Dim3,
    pub block: Dim3,
    pub smem: u32,
    pub stream: CUstream,
    attrs: [CUlaunchAttribute; MAX_ATTRS],
    num_attrs: usize,
}

impl LaunchConfig {
    /// No launch attributes (`kernel<<<grid, block, smem, stream>>>`). `stream`: a [`Stream`] or a raw `CUstream`.
    pub fn plain(grid: Dim3, block: Dim3, smem: u32, stream: impl Into<Stream>) -> Self {
        let empty = CUlaunchAttribute {
            id: 0,
            pad: [0; 4],
            value: CUlaunchAttributeValue { pad: [0; 64] },
        };
        LaunchConfig {
            grid,
            block,
            smem,
            stream: stream.into().as_raw(),
            attrs: [empty; MAX_ATTRS],
            num_attrs: 0,
        }
    }

    /// Programmatic stream serialization = [`pdl_enabled`](crate::pdl_enabled), always as the first attribute.
    pub fn pdl(grid: Dim3, block: Dim3, smem: u32, stream: impl Into<Stream>) -> Self {
        Self::pdl_if(true, grid, block, smem, stream)
    }

    /// Programmatic stream serialization = `enabled && `[`pdl_enabled`](crate::pdl_enabled), always as the first
    /// attribute (present either way): for launches whose caller decides.
    pub fn pdl_if(enabled: bool, grid: Dim3, block: Dim3, smem: u32, stream: impl Into<Stream>) -> Self {
        let mut c = Self::plain(grid, block, smem, stream);
        c.add(LaunchAttr::ProgrammaticStreamSerialization(
            enabled && crate::pdl_enabled(),
        ));
        c
    }

    /// Append an attribute. Panics past [`MAX_ATTRS`].
    pub fn add(&mut self, a: LaunchAttr) -> &mut Self {
        assert!(self.num_attrs < MAX_ATTRS, "more than {MAX_ATTRS} launch attributes");
        self.attrs[self.num_attrs] = a.encode();
        self.num_attrs += 1;
        self
    }

    /// Builder form of [`add`](Self::add).
    pub fn with(mut self, a: LaunchAttr) -> Self {
        self.add(a);
        self
    }

    /// The attributes set so far (encoded).
    pub fn attrs(&self) -> &[CUlaunchAttribute] {
        &self.attrs[..self.num_attrs]
    }

    /// The `CUlaunchConfig` view (also what cuOccupancyMaxActiveClusters / MaxPotentialClusterSize take). Valid while
    /// `self` is neither moved nor dropped (it points at the attributes; the driver only reads them).
    pub fn as_cu(&self) -> CUlaunchConfig {
        CUlaunchConfig {
            gridDimX: self.grid[0],
            gridDimY: self.grid[1],
            gridDimZ: self.grid[2],
            blockDimX: self.block[0],
            blockDimY: self.block[1],
            blockDimZ: self.block[2],
            sharedMemBytes: self.smem,
            hStream: self.stream,
            attrs: if self.num_attrs > 0 {
                self.attrs.as_ptr().cast_mut()
            } else {
                std::ptr::null_mut()
            },
            numAttrs: self.num_attrs as c_uint,
        }
    }
}

/// Launch a kernel of a foreign cubin (or any CUfunction / CUkernel handle) in the current context (made current as
/// the CUDA runtime would, see `cubins::ensure_context`).
///
/// # Safety
/// `f` a valid function / kernel handle; `params[i]` points at a value of kernel parameter i's type (or `params` is
/// empty and the kernel takes none); device pointers inside must be valid for the kernel.
pub unsafe fn launch_raw(f: CUfunction, cfg: &LaunchConfig, params: &mut [*mut c_void]) -> CUresult {
    if let Err(e) = ensure_context() {
        return e;
    }
    launch_current(f, cfg, params)
}

/// [`launch_raw`] in the context that is current (the caller made sure one is).
unsafe fn launch_current(f: CUfunction, cfg: &LaunchConfig, params: &mut [*mut c_void]) -> CUresult {
    let cu = cfg.as_cu();
    let p = if params.is_empty() {
        std::ptr::null_mut()
    } else {
        params.as_mut_ptr()
    };
    cuLaunchKernelEx(&cu, f, p, std::ptr::null_mut())
}

/// Launch with all parameters in one packed buffer laid out as the kernel's parameter block (each parameter at its
/// offset, see [`param_layout`]; e.g. a CuTe DSL or trtllm-gen `KernelParams` built as raw bytes): `extra` =
/// {CU_LAUNCH_PARAM_BUFFER_POINTER, buf, CU_LAUNCH_PARAM_BUFFER_SIZE, &len, CU_LAUNCH_PARAM_END}.
///
/// # Safety
/// `f` a valid function / kernel handle; `buf` holds every parameter of the kernel at its offset, 8-byte aligned or
/// better as the parameters require (`CUtensorMap` members: 64); device pointers inside must be valid for the kernel.
pub unsafe fn launch_packed(f: CUfunction, cfg: &LaunchConfig, buf: &[u8]) -> CUresult {
    if let Err(e) = ensure_context() {
        return e;
    }
    let cu = cfg.as_cu();
    let mut len = buf.len();
    let mut extra = [
        CU_LAUNCH_PARAM_BUFFER_POINTER,
        buf.as_ptr().cast_mut().cast(),
        CU_LAUNCH_PARAM_BUFFER_SIZE,
        (&raw mut len).cast(),
        CU_LAUNCH_PARAM_END,
    ];
    cuLaunchKernelEx(&cu, f, std::ptr::null_mut(), extra.as_mut_ptr())
}

/// (offset, size) of every parameter of a kernel (cuKernelGetParamInfo on a `CUkernel`, or a `CUfunction` cast to
/// one, which the driver accepts), in order: the layout for [`launch_packed`] buffers.
///
/// # Safety
/// `k` a valid kernel handle.
pub unsafe fn param_layout(k: CUkernel) -> Result<Vec<(usize, usize)>, CUresult> {
    let mut v = Vec::new();
    loop {
        let (mut off, mut size) = (0usize, 0usize);
        let r = cuKernelGetParamInfo(k, v.len(), &mut off, &mut size);
        if r == CUDA_ERROR_INVALID_VALUE {
            return Ok(v); // past the last parameter
        }
        if r != CUDA_SUCCESS {
            return Err(r);
        }
        v.push((off, size));
    }
}

/// Launch kernel `k` of the embedded cubins (use the `launch!` macro).
///
/// # Safety
/// As [`launch_raw`].
pub unsafe fn launch_ex(k: Kernel, cfg: &LaunchConfig, params: &mut [*mut c_void], sizes: &[usize]) -> CUresult {
    // The launch's arguments against the kernel's declared parameter sizes (kernels/*.tsv), a property of this crate's
    // source; the declaration against the bundle is checked at load.
    debug_assert!(
        KERNELS[k.0].launch.len() == sizes.len()
            && KERNELS[k.0]
                .launch
                .iter()
                .zip(sizes)
                .all(|(&a, &b)| usize::from(a) == b),
        "{}: launch argument sizes {:?}, declared in kernels/*.tsv {:?}",
        KERNELS[k.0].key,
        sizes,
        KERNELS[k.0].launch
    );
    let l = match ensure_context().and_then(|()| kernels()) {
        Ok(l) => l,
        Err(e) => return e,
    };
    let e = l.attr_err(k.0);
    if e != CUDA_SUCCESS {
        return e;
    }
    // A CUkernel is accepted wherever cuLaunchKernelEx takes a CUfunction (it runs in the current context, made
    // current above).
    launch_current(l.kernels[k.0], cfg, params)
}

/// Launch kernel `kernel` of the embedded cubins whose one parameter is the struct `p`, passed by value (its size is
/// checked as `launch!` checks its arguments).
///
/// # Safety
/// As [`launch_raw`]; `T` has the layout of the kernel's parameter.
pub(crate) unsafe fn launch_struct<T>(kernel: Kernel, cfg: &LaunchConfig, p: &T) -> CUresult {
    let mut params = [(p as *const T).cast_mut().cast::<c_void>()];
    launch_ex(kernel, cfg, &mut params, &[size_of::<T>()])
}

/// `launch!(kernel, &cfg; arg, ...)` -> CUresult: launch kernel `kernel` (a `cubins::k::<cubin>::<KEY>`) of the
/// embedded cubins with [`LaunchConfig`] `cfg` (see the module docs).
macro_rules! launch {
    ($k:expr, $cfg:expr; $($arg:ident),* $(,)?) => {{
        let mut params = [$(&$arg as *const _ as *mut ::std::ffi::c_void),*];
        let sizes = [$(::std::mem::size_of_val(&$arg)),*];
        unsafe { $crate::launch::launch_ex($k, $cfg, &mut params, &sizes) }
    }};
}
pub(crate) use launch;

/// Result of an operation with several launches (like `cudaGetLastError()` after launches whose own results it
/// ignores): the first failed launch's error, if any. Unlike cudaGetLastError it does not see (nor clear) errors of
/// earlier, unrelated CUDA calls.
#[derive(Default)]
pub struct Launches {
    first_err: CUresult,
}

impl Launches {
    pub fn add(&mut self, r: CUresult) {
        if self.first_err == CUDA_SUCCESS {
            self.first_err = r;
        }
    }
    /// [`Error::Cuda`](crate::Error::Cuda) of `op` with the first failed launch's code, if any.
    pub fn result(&self, op: &'static str) -> crate::Result<()> {
        crate::common::cuda(op, self.first_err)
    }
}
