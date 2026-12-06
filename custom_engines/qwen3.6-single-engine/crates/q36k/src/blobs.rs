// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Foreign blobs embedded at build time: every file under `<Q36K_CUBIN_DIR>/blobs/`, named by its path relative to
//! it (sha256-checked prebuilt cubins, JSON forms of their metainfo tables):
//!   fmha/<name>.cubin, fmha/metainfo.json                  trtllm-gen FMHA (attn)
//!   fimoe/gemm/<Name>.cubin, fimoe/gemm/metainfo.json      trtllm-gen dense GEMM (gemm)
//!   fimoe/bmm/<Name>.cubin, fimoe/bmm/metainfo.json        trtllm-gen batched GEMM (moe)
//! Embedded with `.incbin` (no copy through rustc), 256-byte aligned.
//! Empty with Q36K_CHECK_ONLY=1 or Q36K_SKIP_FOREIGN=1: callers report a missing blob as an error.

include!(concat!(env!("OUT_DIR"), "/blobs.rs"));

/// The blob named `name` (e.g. "fmha/metainfo.json"), or None if it was not collected.
pub fn blob(name: &str) -> Option<&'static [u8]> {
    let i = BLOB_NAMES.binary_search(&name).ok()?;
    let (start, end) = blob_range(i);
    // The linker places both symbols of blob i around its bytes in .rodata.
    Some(unsafe { std::slice::from_raw_parts(start, end as usize - start as usize) })
}

/// Names of all blobs, sorted.
pub fn names() -> &'static [&'static str] {
    &BLOB_NAMES
}

/// (name, bytes) of the blobs whose name starts with `prefix` (e.g. "fimoe/bmm/"), in name order.
pub fn under(prefix: &str) -> impl Iterator<Item = (&'static str, &'static [u8])> + '_ {
    let start = BLOB_NAMES.partition_point(|n| *n < prefix);
    BLOB_NAMES[start..]
        .iter()
        .take_while(move |n| n.starts_with(prefix))
        .map(|&n| (n, blob(n).expect("listed blob")))
}

/// A JSON blob deserialized (e.g. a metainfo table into the area's `#[derive(Deserialize)]` types).
pub fn json<T: serde::de::DeserializeOwned>(name: &str) -> Result<T, String> {
    let b =
        blob(name).ok_or_else(|| format!("blob {name} not embedded (Q36K_SKIP_FOREIGN / Q36K_CHECK_ONLY build?)"))?;
    serde_json::from_slice(b).map_err(|e| format!("blob {name}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_sorted_and_resolvable() {
        assert!(BLOB_NAMES.windows(2).all(|w| w[0] < w[1]));
        for n in names() {
            assert!(!blob(n).unwrap().is_empty() || n.ends_with(".json"), "{n}");
        }
        assert!(blob("no/such/blob").is_none());
    }

    /// With foreign blobs collected: every metainfo entry's cubin is embedded, and the tables have the expected sizes
    /// (sm_107a: 30 FMHA, sm_103a: 22; 31 dense GEMM, 334 batched GEMM kernels).
    #[test]
    fn metainfo_tables() {
        for (meta, n) in [
            ("fmha/metainfo.json", if crate::BUNDLE_SM == 107 { 30 } else { 22 }),
            ("fimoe/gemm/metainfo.json", 31),
            ("fimoe/bmm/metainfo.json", 334),
        ] {
            if blob(meta).is_none() {
                eprintln!("{meta}: not collected, skipped");
                continue;
            }
            let v: serde_json::Value = json(meta).unwrap();
            let entries = v["entries"].as_array().unwrap();
            assert_eq!(entries.len(), n, "{meta}");
            for e in entries {
                let b = e["blob"].as_str().unwrap();
                let bytes = blob(b).unwrap_or_else(|| panic!("{meta}: blob {b} missing"));
                assert_eq!(&bytes[..4], b"\x7fELF", "{b}");
            }
        }
    }
}
