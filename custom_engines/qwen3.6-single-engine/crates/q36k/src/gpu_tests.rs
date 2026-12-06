// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! GPU checks of the shared infrastructure (skipped without a CUDA device): every launch attribute and function
//! attribute kind is accepted by the driver, the driver FFI areas need works (tensor maps, occupancy, events,
//! modules), and foreign cubins load from the blobs by their metainfo function names.
use std::ffi::{c_int, c_void, CString};

use crate::cubins::{ensure_context, function, handle, k, set_kernel_attrs, FuncValue, KERNELS};
use crate::ffi::*;
use crate::launch::{dim1, launch_packed, launch_raw, param_layout, LaunchAttr, LaunchConfig};

/// A device the embedded cubins run on (compute capability = crate::BUNDLE_SM) is current.
fn gpu() -> bool {
    let (mut n, mut major, mut minor) = (0, 0, 0);
    let ok = unsafe {
        cuInit(0) == CUDA_SUCCESS
            && cuDeviceGetCount(&mut n) == CUDA_SUCCESS
            && n > 0
            && cuDeviceGetAttribute(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 0) == CUDA_SUCCESS
            && cuDeviceGetAttribute(&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0) == CUDA_SUCCESS
    };
    if !ok || major * 10 + minor != crate::BUNDLE_SM {
        eprintln!("no sm_{} device: skipped", crate::cubins::BUNDLE_ARCH);
        return false;
    }
    ensure_context().is_ok()
}

fn ck(r: CUresult, what: &str) {
    assert_eq!(r, CUDA_SUCCESS, "{what}");
}

/// store_drafts_kernel with n = k = 0: every thread returns at once (any grid works).
unsafe fn launch_noop(cfg: &LaunchConfig) -> CUresult {
    let kern = handle(k::engine::STORE_DRAFTS_KERNEL).unwrap();
    let (mut table, mut ld, mut kk, mut drafts, mut n, mut slots) = (
        std::ptr::null_mut::<i32>(),
        1i64,
        0i64,
        std::ptr::null::<i32>(),
        0i64,
        std::ptr::null::<i32>(),
    );
    let mut p: [*mut c_void; 6] = [
        (&raw mut table).cast(),
        (&raw mut ld).cast(),
        (&raw mut kk).cast(),
        (&raw mut drafts).cast(),
        (&raw mut n).cast(),
        (&raw mut slots).cast(),
    ];
    launch_raw(kern, cfg, &mut p)
}

#[test]
fn launch_attributes() {
    if !gpu() {
        return;
    }
    unsafe {
        let mut s = std::ptr::null_mut();
        ck(cuStreamCreate(&mut s, CU_STREAM_NON_BLOCKING), "stream");
        let mut ev = std::ptr::null_mut();
        ck(cuEventCreate(&mut ev, CU_EVENT_DISABLE_TIMING), "event");
        let g = [4, 1, 1];
        let b = dim1(256);
        let cases: Vec<(&str, LaunchConfig)> = vec![
            ("plain", LaunchConfig::plain(g, b, 0, s)),
            ("pdl", LaunchConfig::pdl(g, b, 0, s)),
            (
                "pdl + cluster 2",
                LaunchConfig::pdl(g, b, 0, s).with(LaunchAttr::ClusterDim([2, 1, 1])),
            ),
            (
                "cluster + policy + preferred",
                LaunchConfig::plain(g, b, 0, s)
                    .with(LaunchAttr::ClusterDim([1, 1, 1]))
                    .with(LaunchAttr::ClusterSchedulingPolicy(CU_CLUSTER_SCHEDULING_POLICY_SPREAD))
                    .with(LaunchAttr::ProgrammaticStreamSerialization(true))
                    .with(LaunchAttr::PreferredClusterDim([2, 1, 1])),
            ),
            (
                "cooperative",
                LaunchConfig::plain(g, b, 0, s).with(LaunchAttr::Cooperative(true)),
            ),
            (
                "CuTe DSL order: PDL off, cluster, cooperative 0",
                LaunchConfig::plain(g, b, 0, s)
                    .with(LaunchAttr::ProgrammaticStreamSerialization(false))
                    .with(LaunchAttr::ClusterDim([2, 1, 1]))
                    .with(LaunchAttr::Cooperative(false)),
            ),
            (
                "priority",
                LaunchConfig::plain(g, b, 0, s).with(LaunchAttr::Priority(0)),
            ),
            (
                "shared memory mode",
                LaunchConfig::plain(g, b, 0, s).with(LaunchAttr::SharedMemoryMode(CU_SHARED_MEMORY_MODE_DEFAULT)),
            ),
            (
                "carveout",
                LaunchConfig::plain(g, b, 0, s).with(LaunchAttr::PreferredSharedMemoryCarveout(50)),
            ),
            (
                "programmatic event",
                LaunchConfig::pdl(g, b, 0, s).with(LaunchAttr::ProgrammaticEvent {
                    event: ev,
                    flags: 0,
                    trigger_at_block_start: false,
                }),
            ),
            (
                "launch completion event",
                LaunchConfig::plain(g, b, 0, s).with(LaunchAttr::LaunchCompletionEvent { event: ev, flags: 0 }),
            ),
        ];
        for (name, cfg) in &cases {
            ck(launch_noop(cfg), name);
            ck(cuStreamSynchronize(s), name);
        }
        // Occupancy with a cluster launch configuration (CUfunction of an own kernel in this context).
        let f = function(k::engine::STORE_DRAFTS_KERNEL).unwrap();
        let cfg = LaunchConfig::plain([8, 1, 1], b, 0, s).with(LaunchAttr::ClusterDim([2, 1, 1]));
        let mut clusters = 0;
        ck(
            cuOccupancyMaxActiveClusters(&mut clusters, f, &cfg.as_cu()),
            "max active clusters",
        );
        assert!(clusters > 0);
        let mut size = 0;
        ck(
            cuOccupancyMaxPotentialClusterSize(&mut size, f, &LaunchConfig::plain(g, b, 0, s).as_cu()),
            "cluster size",
        );
        assert!(size >= 8);
        let mut blocks = 0;
        ck(
            cuOccupancyMaxActiveBlocksPerMultiprocessor(&mut blocks, f, 256, 0),
            "occupancy",
        );
        assert!(blocks > 0);
        ck(cuEventDestroy(ev), "event destroy");
        ck(cuStreamDestroy(s), "stream destroy");
    }
}

#[test]
fn function_attributes() {
    if !gpu() {
        return;
    }
    let kern = handle(k::engine::FILL_DRAFTS_KERNEL).unwrap();
    let mut dev = 0;
    unsafe { ck(cuCtxGetDevice(&mut dev), "device") };
    for (attr, v) in [
        (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 64 << 10),
        (CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100),
        (CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
        (
            CU_FUNC_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
            CU_CLUSTER_SCHEDULING_POLICY_SPREAD,
        ),
        (CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE, CU_SHARED_MEMORY_MODE_DEFAULT),
    ] {
        unsafe {
            ck(
                cuKernelSetAttribute(attr, v, kern, dev),
                &format!("cuKernelSetAttribute({attr})"),
            )
        };
        let mut got: c_int = -7;
        unsafe {
            ck(
                cuKernelGetAttribute(&mut got, attr, kern, dev),
                &format!("cuKernelGetAttribute({attr})"),
            )
        };
        assert_eq!(got, v, "attribute {attr}");
    }
    // Per-device values through the registry path for foreign kernels (CuTe DSL load-time attributes).
    unsafe {
        set_kernel_attrs(
            kern,
            &[
                (
                    CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE,
                    FuncValue::Const(CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY),
                ),
                (
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    FuncValue::DeviceSmemOptin,
                ),
                (CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, FuncValue::Const(1)),
            ],
        )
    }
    .unwrap();
    let (mut optin, mut got) = (0, 0);
    unsafe {
        ck(
            cuDeviceGetAttribute(&mut optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev),
            "optin",
        );
        ck(
            cuKernelGetAttribute(&mut got, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, kern, dev),
            "get",
        );
    }
    eprintln!("device smem opt-in {optin}, kernel static smem accounted: max dynamic {got}");
    assert!(got > 0 && got <= optin);
    // The same on the per-context CUfunction (what foreign-cubin runners use).
    let f = function(k::engine::FILL_DRAFTS_KERNEL).unwrap();
    unsafe {
        ck(
            cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
            "cuFuncSetAttribute",
        );
        let mut regs = 0;
        ck(
            cuFuncGetAttribute(&mut regs, CU_FUNC_ATTRIBUTE_NUM_REGS, f),
            "cuFuncGetAttribute",
        );
        assert!(regs > 0);
    }
}

#[test]
fn tensor_map_and_memory() {
    if !gpu() {
        return;
    }
    unsafe {
        let mut p: CUdeviceptr = 0;
        ck(cuMemAlloc(&mut p, 1 << 20), "cuMemAlloc");
        let mut map = CUtensorMap::default();
        let dims = [256u64, 1024];
        let strides = [512u64]; // bytes, dims beyond the first (bf16 rows of 256)
        let boxd = [64u32, 32];
        let es = [1u32, 1];
        ck(
            cuTensorMapEncodeTiled(
                &mut map,
                CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                2,
                p as *mut c_void,
                dims.as_ptr(),
                strides.as_ptr(),
                boxd.as_ptr(),
                es.as_ptr(),
                CU_TENSOR_MAP_INTERLEAVE_NONE,
                CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
            ),
            "cuTensorMapEncodeTiled",
        );
        assert_ne!(map.opaque, [0; 16]);
        let host = [7u8; 64];
        let mut back = [0u8; 64];
        ck(cuMemcpyHtoD(p, host.as_ptr().cast(), 64), "HtoD");
        ck(
            cuMemsetD32Async(p + 64, 0x01020304, 4, std::ptr::null_mut()),
            "memset32",
        );
        ck(cuMemcpyDtoH(back.as_mut_ptr().cast(), p, 64), "DtoH");
        assert_eq!(host, back);
        ck(cuMemFree(p), "cuMemFree");
    }
}

/// Foreign cubins: every trtllm-gen cubin collected as a blob loads with cuModuleLoadData and exposes the kernel its
/// metainfo entry names (FMHA: mFuncName; GEMM / BMM: mFunctionName).
#[test]
fn foreign_cubins_load() {
    if !gpu() {
        return;
    }
    for (meta, field) in [
        ("fmha/metainfo.json", "mFuncName"),
        ("fimoe/gemm/metainfo.json", "mFunctionName"),
        ("fimoe/bmm/metainfo.json", "mFunctionName"),
    ] {
        let Ok(v) = crate::blobs::json::<serde_json::Value>(meta) else {
            eprintln!("{meta}: not collected, skipped");
            continue;
        };
        let mut n = 0;
        for e in v["entries"].as_array().unwrap() {
            let image = crate::blobs::blob(e["blob"].as_str().unwrap()).unwrap();
            let name = CString::new(e[field].as_str().unwrap()).unwrap();
            unsafe {
                let mut m = std::ptr::null_mut();
                ck(cuModuleLoadData(&mut m, image.as_ptr().cast()), meta);
                let mut f = std::ptr::null_mut();
                ck(
                    cuModuleGetFunction(&mut f, m, name.as_ptr()),
                    &format!("{meta}: {name:?}"),
                );
                ck(cuModuleUnload(m), meta);
            }
            n += 1;
        }
        eprintln!("{meta}: {n} kernels loaded");
    }
}

/// One packed parameter buffer laid out by cuKernelGetParamInfo (the CuTe DSL / trtllm-gen KernelParams path):
/// store_drafts_kernel(slot_drafts, ld, k, drafts, n, slots) writes slot_drafts[slots[b] * ld + j] = drafts[j * n + b].
#[test]
fn packed_params() {
    if !gpu() {
        return;
    }
    let kern = handle(k::engine::STORE_DRAFTS_KERNEL).unwrap();
    let layout = unsafe { param_layout(kern) }.unwrap();
    let sizes: Vec<u16> = layout.iter().map(|&(_, s)| s as u16).collect();
    assert_eq!(
        sizes,
        KERNELS[k::engine::STORE_DRAFTS_KERNEL.0].params,
        "cuKernelGetParamInfo vs manifest"
    );
    unsafe {
        let mut d: CUdeviceptr = 0;
        ck(cuMemAlloc(&mut d, 4096), "alloc");
        ck(cuMemsetD32Async(d, 0xFFFF_FFFF, 1024, std::ptr::null_mut()), "memset");
        let (table, drafts, slots) = (d, d + 1024, d + 2048);
        let (n, kk, ld) = (3i64, 2i64, 4i64);
        let h_drafts: [i32; 6] = [10, 11, 12, 20, 21, 22]; // [k][n]
        let h_slots: [i32; 3] = [5, 0, 2];
        ck(cuMemcpyHtoD(drafts, h_drafts.as_ptr().cast(), 24), "drafts");
        ck(cuMemcpyHtoD(slots, h_slots.as_ptr().cast(), 12), "slots");
        #[repr(C, align(64))]
        struct Buf([u8; 64]);
        let mut buf = Buf([0; 64]);
        let vals: [u64; 6] = [table, ld as u64, kk as u64, drafts, n as u64, slots];
        let end = layout.last().map(|&(o, s)| o + s).unwrap();
        for (&(off, size), v) in layout.iter().zip(vals) {
            buf.0[off..off + size].copy_from_slice(&v.to_ne_bytes()[..size]);
        }
        let cfg = LaunchConfig::pdl(dim1(1), dim1(256), 0, crate::Stream::NULL);
        ck(launch_packed(kern, &cfg, &buf.0[..end]), "launch_packed");
        let mut out = [0i32; 24];
        ck(cuMemcpyDtoH(out.as_mut_ptr().cast(), table, 96), "result");
        for b in 0..3 {
            for j in 0..2 {
                assert_eq!(
                    out[(h_slots[b] * 4) as usize + j],
                    h_drafts[j * 3 + b],
                    "slot of b={b}, j={j}"
                );
            }
        }
        assert_eq!(out[4], -1, "slot 1 untouched");
        ck(cuMemFree(d), "free");
    }
}
