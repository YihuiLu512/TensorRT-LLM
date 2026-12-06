// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-env-changed=PROTO_ROOT");
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    let proto_root = match std::env::var("PROTO_ROOT") {
        Ok(p) if !p.is_empty() => PathBuf::from(p),
        _ => manifest_dir.join("../../../contracts"),
    };
    let proto_root = proto_root.canonicalize().map_err(|e| {
        format!(
            "trtllm.engine.v1 proto root not found at {} (set PROTO_ROOT to override): {e}",
            proto_root.display()
        )
    })?;

    let proto_names = [
        "engine/v1/common.proto",
        "engine/v1/disagg.proto",
        "engine/v1/stats.proto",
        "engine/v1/capabilities.proto",
        "engine/v1/request.proto",
        "engine/v1/output.proto",
        "engine/v1/session.proto",
        "engine/v1/control.proto",
    ];
    let proto_files: Vec<PathBuf> = proto_names.iter().map(|p| proto_root.join(p)).collect();
    for p in &proto_files {
        println!("cargo:rerun-if-changed={}", p.display());
    }

    // Pure-Rust protox compiler produces FileDescriptorSet with zero external `protoc` binary dependency.
    let fds = protox::compile(&proto_files, [&proto_root])?;
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_fds(fds)?;
    Ok(())
}
