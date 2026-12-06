// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Embed the kernel cubins and foreign blobs, generate the kernel table, the blob table and the parameter-ABI
// assertions, and link the CUDA driver. Areas list their kernels in their own files:
//   kernels/<area>.tsv     "<cubin> TAB <kernel key> TAB <parameter sizes>" per kernel the area's cubins contain (the
//                          sizes crates/q36k launches each kernel with; must equal the bundle's manifest.tsv)
//   (the bundle build script build.sh, run when Q36K_CUBIN_DIR is unset, has its own per-area inputs)
//
// Inputs:
//   Q36K_CUBIN_DIR=<dir>   prebuilt bundle: cubins + manifest.tsv + abi.tsv + blobs/ (no CUDA compiler is needed, only
//                          a C compiler for nvtx.c and the CUDA headers)
//   otherwise              run the bundle build script into $OUT_DIR/cubins (needs nvcc, cuobjdump, c++filt, python3)
//   Q36K_CHECK_ONLY=1      no cubins, no blobs: kernel ids from kernels/*.tsv only, no ABI assertions. For cargo check
//                          / rust-analyzer, and for CPU-only builds that never launch a kernel (q36-server / q36-text
//                          tests, q36-mock-engine): they link as usual (CUDA toolkit libraries, C compiler for nvtx.c),
//                          but loading the kernels fails (a CUDA error); a cargo warning says so. cuda.h may be
//                          missing (Q36K_CUDA_VERSION = 0)
//   CUDA_HOME              CUDA toolkit (default /usr/local/cuda)
//   Q36K_SKIP_FOREIGN=1    (bundle build script) no foreign blobs; only for builds that use none
//   Q36K_CUBIN_ARCH        (bundle build script) target arch, e.g. 103a (default 107a)
// Emits Q36K_BUNDLE_ARCH (107a or 103a): the bundle's single target arch, from <cubin dir>/ARCH ("sm_<arch>"), else
// the `arch sm_<arch>` line of <cubin dir>/VERSION, else 107a (bundles from before ARCH); 107a with Q36K_CHECK_ONLY.
// Other archs are rejected.
// Generated into $OUT_DIR:
//   kernels.rs  the cubins (include_bytes, 256-byte aligned), one KernelDesc per kernel (cubin, key, mangled name,
//               parameter sizes from the cubin's EIATTR_KPARAM_INFO and from kernels/*.tsv) in kernels/*.tsv order
//               (files sorted by name), and `pub mod k { pub mod <cubin> { pub const <IDENT>: Kernel } }` (IDENT =
//               key upper-cased)
//   blobs.rs    every file under <cubin dir>/blobs, embedded with .incbin (global_asm, 256-byte aligned), and the
//               sorted name table behind crate::blobs::blob(name) (name = path relative to blobs/)
//   abi.rs      const assertions: size / align of each #[repr(C)] parameter struct and offset / size of each field
//               equal the device code's layouts, and each checked Rust constant equals the device constant (the
//               bundle's abi.tsv; rows "<path> - <size> <align>", "<path> <field> <offset> <size>",
//               "<path> = <value> 0"; a path "crate::<x>::crate::<y>" is "crate::<y>")
// Sets cfg `q36k_check_only` for Q36K_CHECK_ONLY builds (no abi.rs assertions: constants only they read are unused).
// Also compiles nvtx.c (NVTX v3 is header-only C: engine::nvtx_push / nvtx_pop) into a static library.
use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Kernel {
    cubin: String,
    key: String,
    mangled: String,
    /// Parameter sizes in the bundle (manifest.tsv; empty with Q36K_CHECK_ONLY).
    params: String,
    /// Parameter sizes crates/q36k launches the kernel with (kernels/*.tsv; "-" there = none).
    launch: String,
}

fn ident(key: &str) -> String {
    let mut s = String::new();
    for c in key.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c.to_ascii_uppercase());
        } else if !s.ends_with('_') {
            s.push('_');
        }
    }
    s.trim_matches('_').to_string()
}

fn read_tsv(path: &Path) -> Vec<Vec<String>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .map(|l| l.split('\t').map(str::to_string).collect())
        .collect()
}

/// Files of a directory with the given extension, sorted by name (rerun-if-changed on the directory).
fn list_dir(dir: &Path, ext: &str) -> Vec<PathBuf> {
    println!("cargo:rerun-if-changed={}", dir.display());
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == ext))
        .collect();
    v.sort();
    for p in &v {
        println!("cargo:rerun-if-changed={}", p.display());
    }
    v
}

/// Every file under `dir`, as (path relative to dir with '/' separators, absolute path), sorted by name.
fn walk(dir: &Path, rel: &str, out: &mut Vec<(String, PathBuf)>) {
    for e in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read {}: {e}", dir.display())) {
        let e = e.unwrap();
        let name = e.file_name().into_string().expect("blob names are UTF-8");
        let r = if rel.is_empty() { name } else { format!("{rel}/{name}") };
        if e.file_type().unwrap().is_dir() {
            walk(&e.path(), &r, out);
        } else {
            out.push((r, e.path()));
        }
    }
}

fn main() {
    for v in [
        "Q36K_CUBIN_DIR",
        "Q36K_CHECK_ONLY",
        "CUDA_HOME",
        "CC",
        "Q36K_SKIP_FOREIGN",
        "Q36K_CUBIN_ARCH",
    ] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let cubins_src = manifest_dir.join("../../csrc/cubins");
    println!("cargo:rerun-if-changed=nvtx.c");
    let check_only = std::env::var_os("Q36K_CHECK_ONLY").is_some_and(|v| v == "1");
    let cuda = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into());
    // CUDA_VERSION of the toolkit's cuda.h (= cudaRuntimeGetVersion() of the toolkit's cudart), for areas that
    // reproduce it without linking cudart: env!("Q36K_CUDA_VERSION"). Required (0 would silently change kernel
    // availability and the autotune cache key), except for Q36K_CHECK_ONLY builds, which launch nothing.
    let cuda_h = Path::new(&cuda).join("include/cuda.h");
    println!("cargo:rerun-if-changed={}", cuda_h.display());
    let cuda_version = match std::fs::read_to_string(&cuda_h) {
        Ok(text) => text
            .lines()
            .find_map(|l| {
                l.trim()
                    .strip_prefix("#define CUDA_VERSION")?
                    .trim()
                    .parse::<u32>()
                    .ok()
            })
            .expect("no #define CUDA_VERSION in cuda.h"),
        Err(_) if check_only => 0,
        Err(e) => panic!(
            "{}: {e} (set CUDA_HOME to the CUDA toolkit; Q36K_CHECK_ONLY=1 builds without it)",
            cuda_h.display()
        ),
    };
    println!("cargo:rustc-env=Q36K_CUDA_VERSION={cuda_version}");
    println!("cargo:rustc-check-cfg=cfg(q36k_check_only)");
    if check_only {
        println!("cargo:rustc-cfg=q36k_check_only");
        println!(
            "cargo:warning=q36k: Q36K_CHECK_ONLY=1: no kernels embedded; binaries linking q36k fail at the first kernel \
             load (a CUDA error)"
        );
    }

    let mut want: Vec<(String, String, String)> = Vec::new();
    for f in list_dir(&manifest_dir.join("kernels"), "tsv") {
        want.extend(read_tsv(&f).into_iter().map(|r| {
            assert!(
                r.len() == 3,
                "{}: lines are <cubin> TAB <key> TAB <parameter sizes>: {r:?}",
                f.display()
            );
            let sizes = if r[2] == "-" { String::new() } else { r[2].clone() };
            (r[0].clone(), r[1].clone(), sizes)
        }));
    }
    let (dir, kernels, abi) = if check_only {
        let ks = want
            .iter()
            .map(|(c, k, s)| Kernel {
                cubin: c.clone(),
                key: k.clone(),
                mangled: String::new(),
                params: String::new(),
                launch: s.clone(),
            })
            .collect::<Vec<_>>();
        println!("cargo:rustc-env=Q36K_BUNDLE_ARCH=107a");
        (None, ks, Vec::new())
    } else {
        let dir = match std::env::var("Q36K_CUBIN_DIR") {
            Ok(d) => PathBuf::from(d),
            Err(_) => {
                assert!(
                    cubins_src.join("build.sh").exists(),
                    "set Q36K_CUBIN_DIR to the prebuilt cubins (no kernel sources in this tree)"
                );
                let d = out.join("cubins");
                // Everything the bundle build script reads: its lists and scripts, the area sources it compiles.
                println!("cargo:rerun-if-changed={}", cubins_src.display());
                for d in [
                    "misc",
                    "sample",
                    "common",
                    "include",
                    "attn",
                    "gdn",
                    "gemm",
                    "moe",
                    "third_party",
                ] {
                    println!(
                        "cargo:rerun-if-changed={}",
                        manifest_dir.join("../../csrc").join(d).display()
                    );
                }
                let st = Command::new("bash")
                    .arg(cubins_src.join("build.sh"))
                    .arg(&d)
                    .status()
                    .expect("run the bundle build script");
                assert!(
                    st.success(),
                    "bundle build script {} failed",
                    cubins_src.join("build.sh").display()
                );
                d
            }
        };
        let dir = dir
            .canonicalize()
            .unwrap_or_else(|e| panic!("Q36K_CUBIN_DIR {}: {e}", dir.display()));
        println!("cargo:rerun-if-changed={}", dir.join("manifest.tsv").display());
        println!("cargo:rerun-if-changed={}", dir.join("abi.tsv").display());
        // rerun-if-changed only on a file that exists (a missing one reruns build.rs on every build).
        let arch = if let Ok(t) = std::fs::read_to_string(dir.join("ARCH")) {
            println!("cargo:rerun-if-changed={}", dir.join("ARCH").display());
            t.trim().to_string()
        } else if let Ok(t) = std::fs::read_to_string(dir.join("VERSION")) {
            println!("cargo:rerun-if-changed={}", dir.join("VERSION").display());
            t.lines()
                .find_map(|l| l.trim().strip_prefix("arch ").map(|a| a.trim().to_string()))
                .unwrap_or_else(|| "sm_107a".into())
        } else {
            "sm_107a".into()
        };
        let arch = arch
            .strip_prefix("sm_")
            .unwrap_or_else(|| panic!("{}: bad bundle arch {arch:?}", dir.display()));
        assert!(
            arch == "107a" || arch == "103a",
            "{}: bundle arch sm_{arch} is unsupported (sm_107a or sm_103a)",
            dir.display()
        );
        println!("cargo:rustc-env=Q36K_BUNDLE_ARCH={arch}");
        let mut found: Vec<Kernel> = read_tsv(&dir.join("manifest.tsv"))
            .into_iter()
            .map(|r| Kernel {
                cubin: r[0].clone(),
                key: r[1].clone(),
                mangled: r[2].clone(),
                params: r[3].clone(),
                launch: String::new(),
            })
            .collect();
        let mut ks = Vec::new();
        let mut missing = Vec::new();
        for (c, key, sizes) in &want {
            match found.iter().position(|k| k.cubin == *c && k.key == *key) {
                Some(i) => {
                    let mut k = found.swap_remove(i);
                    k.launch = sizes.clone();
                    ks.push(k)
                }
                None => missing.push(format!("{c}\t{key}")),
            }
        }
        let extra: Vec<String> = found.iter().map(|k| format!("{}\t{}", k.cubin, k.key)).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "kernels/*.tsv do not match the kernels of {}/manifest.tsv\n  only in kernels/*.tsv: {missing:?}\n  only \
             in the cubins: {extra:?}",
            dir.display()
        );
        // The scalar parameter list is not part of the key: a bundle of another version can keep a kernel's key and
        // change its parameters, which the launches would then pass wrongly.
        let differ: Vec<String> = ks
            .iter()
            .filter(|k| k.params != k.launch)
            .map(|k| {
                format!(
                    "{}\t{}: launched with [{}], the cubin's are [{}]",
                    k.cubin, k.key, k.launch, k.params
                )
            })
            .collect();
        assert!(
            differ.is_empty(),
            "the parameter sizes of kernels/*.tsv do not match {}/manifest.tsv:\n  {}",
            dir.display(),
            differ.join("\n  ")
        );
        let abi = read_tsv(&dir.join("abi.tsv"));
        (Some(dir), ks, abi)
    };

    // ---- kernels.rs ----
    let mut cubins: Vec<String> = Vec::new();
    for k in &kernels {
        if !cubins.contains(&k.cubin) {
            cubins.push(k.cubin.clone());
        }
    }
    let mut g = String::new();
    writeln!(g, "// Generated by crates/q36k/build.rs -- do not edit.").unwrap();
    writeln!(g, "pub(crate) const NUM_CUBINS: usize = {};", cubins.len()).unwrap();
    writeln!(g, "pub(crate) const NUM_KERNELS: usize = {};", kernels.len()).unwrap();
    for (i, c) in cubins.iter().enumerate() {
        match &dir {
            Some(d) => {
                let p = d.join(format!("{c}.cubin"));
                println!("cargo:rerun-if-changed={}", p.display());
                writeln!(
                    g,
                    "static CUBIN_{i}: &Aligned<[u8]> = &Aligned(*include_bytes!({:?}));",
                    p.display()
                )
                .unwrap()
            }
            None => writeln!(g, "static CUBIN_{i}: &Aligned<[u8]> = &Aligned([0u8; 0]);").unwrap(),
        }
    }
    writeln!(g, "pub(crate) static CUBINS: [(&str, &[u8]); NUM_CUBINS] = [").unwrap();
    for (i, c) in cubins.iter().enumerate() {
        writeln!(g, "    ({c:?}, &CUBIN_{i}.0),").unwrap();
    }
    writeln!(g, "];").unwrap();
    writeln!(g, "pub(crate) static KERNELS: [KernelDesc; NUM_KERNELS] = [").unwrap();
    for k in &kernels {
        let ci = cubins.iter().position(|c| *c == k.cubin).unwrap();
        writeln!(
            g,
            "    KernelDesc {{ cubin: {ci}, key: {:?}, name: c{:?}, params: &[{}], launch: &[{}] }},",
            k.key, k.mangled, k.params, k.launch
        )
        .unwrap();
    }
    writeln!(g, "];").unwrap();
    writeln!(g, "/// Kernel ids (index into KERNELS): `k::<cubin>::<KEY>`.").unwrap();
    writeln!(g, "pub mod k {{").unwrap();
    let mut by_cubin: BTreeMap<&str, Vec<(usize, &Kernel)>> = BTreeMap::new();
    for (i, k) in kernels.iter().enumerate() {
        by_cubin.entry(&k.cubin).or_default().push((i, k));
    }
    for (c, ks) in &by_cubin {
        writeln!(g, "    #[allow(dead_code)]\n    pub mod {c} {{").unwrap();
        writeln!(g, "        use super::super::Kernel;").unwrap();
        let mut seen = HashSet::new();
        for (i, k) in ks {
            let id = ident(&k.key);
            assert!(seen.insert(id.clone()), "two kernels of cubin {c} named {id}");
            writeln!(g, "        pub const {id}: Kernel = Kernel({i}); // {}", k.key).unwrap();
        }
        writeln!(g, "    }}").unwrap();
    }
    writeln!(g, "}}").unwrap();
    std::fs::write(out.join("kernels.rs"), g).unwrap();

    // ---- blobs.rs ----
    let mut blobs = Vec::new();
    if let Some(d) = &dir {
        let bd = d.join("blobs");
        if bd.is_dir() {
            println!("cargo:rerun-if-changed={}", bd.display());
            walk(&bd, "", &mut blobs);
        }
    }
    blobs.sort();
    let mut b = String::new();
    writeln!(b, "// Generated by crates/q36k/build.rs -- do not edit.").unwrap();
    writeln!(b, "pub(crate) const NUM_BLOBS: usize = {};", blobs.len()).unwrap();
    if !blobs.is_empty() {
        let mut asm = String::from(".pushsection .rodata.q36k_blobs,\"a\"\n");
        for (i, (_, p)) in blobs.iter().enumerate() {
            println!("cargo:rerun-if-changed={}", p.display());
            let ps = p.to_str().expect("UTF-8 blob path");
            assert!(
                !ps.contains('"') && !ps.contains('\\'),
                "blob path with a quote or backslash: {ps}"
            );
            write!(
                asm,
                ".balign 256\n.globl q36k_blob_{i}\n.hidden q36k_blob_{i}\nq36k_blob_{i}:\n.incbin \"{ps}\"\n\
                 .globl q36k_blob_{i}_end\n.hidden q36k_blob_{i}_end\nq36k_blob_{i}_end:\n"
            )
            .unwrap();
        }
        asm.push_str(".popsection\n");
        writeln!(b, "std::arch::global_asm!({asm:?});").unwrap();
        writeln!(b, "extern \"C\" {{").unwrap();
        for i in 0..blobs.len() {
            writeln!(b, "    static q36k_blob_{i}: u8;\n    static q36k_blob_{i}_end: u8;").unwrap();
        }
        writeln!(b, "}}").unwrap();
    }
    writeln!(b, "pub(crate) static BLOB_NAMES: [&str; NUM_BLOBS] = [").unwrap();
    for (n, _) in &blobs {
        writeln!(b, "    {n:?},").unwrap();
    }
    writeln!(b, "];").unwrap();
    writeln!(b, "/// [start, end) of blob i.").unwrap();
    writeln!(b, "#[allow(unused_variables, unused_unsafe, clippy::match_single_binding)]\nfn blob_range(i: usize) -> (*const u8, *const u8) {{").unwrap();
    writeln!(b, "    unsafe {{ match i {{").unwrap();
    for i in 0..blobs.len() {
        writeln!(
            b,
            "        {i} => (&raw const q36k_blob_{i}, &raw const q36k_blob_{i}_end),"
        )
        .unwrap();
    }
    writeln!(b, "        _ => unreachable!(),\n    }} }}\n}}").unwrap();
    std::fs::write(out.join("blobs.rs"), b).unwrap();

    // ---- abi.rs ----
    let mut a = String::new();
    writeln!(a, "// Generated by crates/q36k/build.rs from abi.tsv -- do not edit.").unwrap();
    for r in &abi {
        let (path, field, x, y) = (&r[0], &r[1], &r[2], &r[3]);
        // A probe's absolute R ("crate::<area>::" + "crate::HIDDEN").
        let path = path.rfind("::crate::").map_or(path.as_str(), |i| &path[i + 2..]);
        if field == "=" {
            writeln!(
                a,
                "const _: () = assert!(({path}) as i128 == {x}, \"{path} = {x} in the device code\");"
            )
            .unwrap();
        } else if field == "-" {
            writeln!(
                a,
                "const _: () = assert!(size_of::<{path}>() == {x} && align_of::<{path}>() == {y}, \"{path}: size {x}, align {y} in the device code\");"
            )
            .unwrap();
        } else {
            let f = if matches!(
                field.as_str(),
                "in" | "type" | "ref" | "mod" | "fn" | "match" | "loop" | "move"
            ) {
                format!("r#{field}")
            } else {
                field.clone()
            };
            writeln!(
                a,
                "const _: () = assert!(offset_of!({path}, {f}) == {x} && field_size(|s: &{path}| &s.{f}) == {y}, \"{path}.{field}: offset {x}, size {y} in the device code\");"
            )
            .unwrap();
        }
    }
    std::fs::write(out.join("abi.rs"), a).unwrap();

    // ---- NVTX shim, driver, per-area link libraries ----
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let obj = out.join("nvtx.o");
    let st = Command::new(&cc)
        .args(["-O2", "-fPIC", "-c"])
        .arg(format!("-I{cuda}/include"))
        .arg(manifest_dir.join("nvtx.c"))
        .arg("-o")
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("run {cc}: {e}"));
    assert!(st.success(), "compiling nvtx.c failed");
    let lib = out.join("libq36k_nvtx.a");
    let _ = std::fs::remove_file(&lib);
    let st = Command::new("ar")
        .arg("crs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("run ar");
    assert!(st.success(), "ar failed");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=q36k_nvtx");
    let triple = match std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("aarch64") => "sbsa-linux",
        _ => "x86_64-linux",
    };
    for d in [
        format!("{cuda}/lib64"),
        format!("{cuda}/targets/{triple}/lib"),
        format!("{cuda}/lib64/stubs"),
    ] {
        if Path::new(&d).exists() {
            println!("cargo:rustc-link-search=native={d}");
        }
    }
    println!("cargo:rustc-link-lib=dylib=cuda");
}
