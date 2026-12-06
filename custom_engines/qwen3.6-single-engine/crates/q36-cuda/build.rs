// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Link the CUDA runtime (static: libcudart_static.a, which needs libdl / librt / libpthread of glibc) and the driver.
// CUDA_HOME defaults to /usr/local/cuda; libcuda.so comes from the driver install (system lib dir) or the toolkit stubs
// when building without a driver.
fn main() {
    let cuda = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into());
    // targets/<triple>/lib: x86_64-linux for x86_64 targets, sbsa-linux for aarch64 (Grace/Vera).
    let triple = match std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("aarch64") => "sbsa-linux",
        _ => "x86_64-linux",
    };
    for dir in [format!("{cuda}/lib64"), format!("{cuda}/targets/{triple}/lib"), format!("{cuda}/lib64/stubs")] {
        if std::path::Path::new(&dir).exists() {
            println!("cargo:rustc-link-search=native={dir}");
        }
    }
    println!("cargo:rustc-link-lib=static:-bundle=cudart_static");
    for l in ["dl", "rt", "pthread"] {
        println!("cargo:rustc-link-lib=dylib={l}");
    }
    println!("cargo:rustc-link-lib=dylib=cuda");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
}
