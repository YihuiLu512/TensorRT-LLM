// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The parameter check of the CuTe DSL launches: every launch captured from the CuTe DSL launchers
//! (`<set>/capture.jsonl`; several shapes per form, all 168 forms) is rebuilt by this crate's rules from the same call
//! and compared, together with the grid, block, dynamic smem, launch attributes and load-time function attributes. A
//! CuTe DSL upgrade or kernel change that alters the parameter ABI fails here.
//!
//! CUtensorMap parameters are compared by their encode arguments, not their bytes: the CuTe DSL launcher encodes
//! descriptors with the CuTe DSL's own inline encoder, Rust calls the running driver's `cuTensorMapEncodeTiled`, and
//! the descriptor format is the driver's (bits outside the encode arguments differ between encoders and driver
//! versions). [`decode_tmap`] turns the captured descriptor into `cuTensorMapEncodeTiled` arguments (dtype, rank,
//! address, dims, byte strides, box, element strides, interleave, swizzle, L2 promotion, OOB fill), which must equal
//! the arguments the Rust builder passed ([`super::EncodeArgs`]). Every other parameter is compared byte for byte,
//! except the bytes the CuTe DSL launcher leaves uninitialized (`<family>::pad`).
//!
//! `Q36K_CUTE_CHECK=<set dir>[:<set dir>...] cargo test -p q36k cute::check` (needs the CUDA driver for
//! cuTensorMapEncodeTiled and a GPU for the module loads). Without Q36K_CUTE_CHECK the tests only report a skip.
use std::ffi::c_int;

use serde_json::Value;

use super::bf16::Bf16Args;
use super::gdn::GdnArgs;
use super::kf::KfArgs;
use super::mx107::Mx107Args;
use super::{bf16, driver_attrs, gdn, kf, mx107, EncodeArgs, FormDesc, CUTE};
use crate::cubins::ensure_context;
use crate::ffi::{cuTensorMapEncodeTiled, CUtensorMap, CUDA_SUCCESS};
use crate::DevPtr;

/// The uninitialized-bytes rule of a family (`<family>::pad`).
type PadFn = fn(&FormDesc, usize) -> Option<(usize, usize)>;

fn u(v: &Value, k: &str) -> u64 {
    v[k].as_u64().unwrap_or_else(|| panic!("case field {k}: {v}"))
}
fn i(v: &Value, k: &str) -> i64 {
    v[k].as_i64().unwrap_or_else(|| panic!("case field {k}: {v}"))
}
fn p(v: &Value, k: &str) -> DevPtr {
    DevPtr::new(u(v, k))
}

/// Rebuild one captured launch; returns the mismatches found.
fn check_record(nsm: c_int, r: &Value) -> Vec<String> {
    let form = r["form"].as_str().unwrap();
    let c = &*CUTE;
    let Some(d) = c.form(form) else {
        return vec![format!("{form}: not in the embedded forms.json")];
    };
    let set = c
        .sets
        .iter()
        .find(|s| s.nsm == nsm)
        .unwrap_or_else(|| panic!("no embedded set for {nsm} SMs"));
    let case = &r["case"];
    let mut bad = Vec::new();
    let (grid, buf, pad): (_, _, PadFn) = if form.starts_with("mx107_") {
        let t = set.gemm.iter().find(|t| t.t == form || t.n == form).unwrap();
        let args = Mx107Args {
            y: p(case, "y"),
            xq: p(case, "xq"),
            xsf: p(case, "xsf"),
            wq: p(case, "wq"),
            wsf: p(case, "wsf"),
            m: i(case, "m"),
            n: i(case, "n"),
            k: i(case, "k"),
        };
        let (g, b) = mx107::build(d, t.max_ctas, &args, p(case, "alpha")).unwrap();
        (g, b, mx107::pad)
    } else if form.starts_with("bf16_") {
        let t = set.bf16.iter().find(|t| t.t == form || t.n == form).unwrap();
        let args = Bf16Args {
            y: p(case, "y"),
            x: p(case, "x"),
            w: p(case, "w"),
            m: i(case, "m"),
            n: i(case, "n"),
            k: i(case, "k"),
            ld_x: i(case, "ldx"),
            ld_y: i(case, "ldy"),
        };
        let (g, b) = bf16::build(d, t.max_ctas, &args).unwrap();
        (g, b, bf16::pad)
    } else if form.starts_with("gdn_fi") {
        let vs = i(case, "v_split") as c_int;
        let a = GdnArgs {
            q: p(case, "q"),
            k: p(case, "k"),
            v: p(case, "v"),
            alpha: p(case, "gate"),
            beta: p(case, "beta"),
            o: p(case, "o"),
            num_rows: i(case, "T") as i32,
            bounds: p(case, "bounds"),
            n: i(case, "n") as i32,
            in_pool: p(case, "in_pool"),
            in_stride: i(case, "in_stride"),
            out_pool: p(case, "out_pool"),
            out_stride: i(case, "out_stride"),
            slots: p(case, "slots"),
            ck_pool: p(case, "ck_pool"),
            ck_stride: i(case, "ck_stride"),
            ck_idx: p(case, "ck_idx"),
            ck_idx_len: i(case, "ck_idx_len") as i32,
            ck_every: i(case, "ck_every") as i32,
            tensormap_ws: p(case, "ws"),
        };
        let cap = set.gdn.grid_cap[&vs.to_string()];
        let (g, b) = gdn::build(d, cap, &a, vs).unwrap();
        (g, b, gdn::pad)
    } else {
        let tactic = i(case, "variant") as i32;
        let grid = set.kf.tactics.iter().find(|t| t.id == tactic).unwrap().grid;
        let a = KfArgs {
            q: p(case, "q"),
            kv_cache: p(case, "kv"),
            page_table: p(case, "bt"),
            out: p(case, "out"),
            work_rows: p(case, "plan"),
            cta_bins: p(case, "bins"),
            partial_o: p(case, "po"),
            partial_ml: p(case, "pml"),
            merge_rows: p(case, "mrg"),
            merge_bins: p(case, "mbin"),
            num_tokens: i(case, "ntok"),
            num_pages: i(case, "npage"),
            num_seqs: i(case, "nreq"),
            num_work_rows: i(case, "nwork"),
            num_slots: i(case, "nslot"),
            num_merge_rows: i(case, "nmrg"),
            counters: DevPtr::new(i(case, "cnt_base") as u64),
            scale_log2: case["scale_log2"].as_f64().unwrap() as f32,
            out_scale: case["out_scale"].as_f64().unwrap() as f32,
        };
        let (g, b) = kf::build(d, grid, &a).unwrap();
        (g, b, kf::pad)
    };
    let tag = format!("{form} {case}");
    let ref_grid: Vec<u32> = serde_json::from_value(r["grid"].clone()).unwrap();
    if ref_grid != grid {
        bad.push(format!("{tag}: grid {grid:?}, CuTe DSL launcher {ref_grid:?}"));
    }
    let block: Vec<u32> = serde_json::from_value(r["block"].clone()).unwrap();
    if block != d.block || r["smem"].as_u64() != Some(u64::from(d.smem)) || r["kernel"].as_str() != Some(&d.kernel) {
        bad.push(format!("{tag}: block / smem / kernel differ from the manifest"));
    }
    let attrs: Vec<Vec<i64>> = serde_json::from_value(r["attrs"].clone()).unwrap();
    let want = vec![
        vec![6, i64::from(d.pdl), 0, 0],
        vec![
            4,
            i64::from(d.cluster[0]),
            i64::from(d.cluster[1]),
            i64::from(d.cluster[2]),
        ],
        vec![2, i64::from(d.cooperative), 0, 0],
    ];
    if attrs != want {
        bad.push(format!("{tag}: launch attributes {attrs:?}, launcher sets {want:?}"));
    }
    let load: Vec<(c_int, c_int)> = serde_json::from_value(r["load_attrs"].clone()).unwrap();
    if load != d.load_attrs || driver_attrs(&load).is_err() {
        bad.push(format!(
            "{tag}: load-time attributes {load:?} vs manifest {:?}",
            d.load_attrs
        ));
    }
    let params: Vec<(usize, usize)> = serde_json::from_value(r["params"].clone()).unwrap();
    if params != d.params {
        bad.push(format!("{tag}: parameter layout differs from the manifest"));
        return bad;
    }
    let refb = hex(r["bytes"].as_str().unwrap());
    let mine = buf.bytes();
    if refb.len() != mine.len() {
        bad.push(format!(
            "{tag}: {} parameter bytes, CuTe DSL launcher {}",
            mine.len(),
            refb.len()
        ));
        return bad;
    }
    let mut encoded: Vec<usize> = buf.encoded.iter().map(|&(off, _)| off).collect();
    let mut tma: Vec<usize> = d.tma.iter().map(|t| d.params[t.param].0).collect();
    encoded.sort_unstable();
    tma.sort_unstable();
    if encoded != tma {
        bad.push(format!(
            "{tag}: descriptors encoded at offsets {encoded:?}, the manifest's are at {tma:?}"
        ));
    }
    for (pi, &(off, size)) in d.params.iter().enumerate() {
        if d.tma.iter().any(|t| t.param == pi) {
            let Some((_, rust)) = buf.encoded.iter().find(|&&(o, _)| o == off) else {
                continue; // reported above
            };
            match decode_tmap(&refb[off..off + size]) {
                Ok(gen) if gen == *rust => {}
                Ok(gen) => bad.push(format!(
                    "{tag}: parameter {pi} (@{off}, CUtensorMap) encode arguments differ:\n  generated {gen:?}\n  \
                     rust      {rust:?}"
                )),
                Err(e) => bad.push(format!("{tag}: parameter {pi} (@{off}, CUtensorMap): {e}")),
            }
            continue;
        }
        let skip = pad(d, pi);
        let differs =
            (0..size).any(|b| !skip.is_some_and(|(s, e)| (s..e).contains(&b)) && refb[off + b] != mine[off + b]);
        if differs {
            bad.push(format!(
                "{tag}: parameter {pi} (@{off}+{size}) differs:\n  generated {}\n  rust      {}",
                to_hex(&refb[off..off + size]),
                to_hex(&mine[off..off + size])
            ));
        }
    }
    bad
}

/// Bits of descriptor bytes 0..63 that belong to no `cuTensorMapEncodeTiled` argument: (byte, mask). Byte 8 bits
/// 0-3 (the CuTe DSL encoder writes 2, the driver 0) and byte 10 bit 5 (the CuTe DSL encoder sets it on some
/// descriptors; the CUDA 13.4 driver too, driver 620.70.06 never); no `cuTensorMapEncodeTiled` argument changes them.
/// Bytes 64..127 are not part of the format the CuTe DSL encoder writes (it leaves them uninitialized).
const NOT_ARGUMENTS: [(usize, u8); 2] = [(8, 0x0f), (10, 0x20)];

/// (data type code, TF32 flag) the driver writes per CUtensorMapDataType UINT8 .. 16U4_ALIGN8B (probe of the GR100
/// driver 615.71.09; the 16U4_ALIGN16B / 16U6_ALIGN16B codes are not known and fail the decoder).
const DTYPE_CODES: [(u8, u8); 14] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (9, 0),
    (10, 0),
    (8, 0),
    (7, 1),
    (8, 1),
    (11, 0),
];

/// The `cuTensorMapEncodeTiled` arguments a descriptor encodes (bytes 0..63; positions from a probe of every
/// argument against the driver; [`decoder_inverts_driver_encode`] checks them against the running driver): address
/// 0..7; rank - 1 in byte 8 bits 4-6; data type code byte 8 bit 7 + byte 9 bits 0-2 << 1 with the TF32 flag byte 10
/// bit 0 ([`DTYPE_CODES`]); interleave byte 9 bits 3-4; swizzle byte 9 bits 5-6 (+ the 128B atom in byte 10 bits
/// 3-4); OOB fill byte 9 bit 7; L2 promotion byte 10 bits 1-2; byte strides >> 4 as u32 at 12 + 4i with bits 36-39
/// in the nibble i of the u32 at 28; dims - 1 as u32 at 32 + 4i; element strides - 1 in 3 bits each at 52; box - 1
/// at 55 + i. The descriptor is re-packed from the decoded arguments and must equal bytes 0..63 outside
/// [`NOT_ARGUMENTS`]: a bit this decoder does not know fails the check instead of being ignored.
pub(crate) fn decode_tmap(b: &[u8]) -> Result<EncodeArgs, String> {
    let rd32 = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let rank = usize::from((b[8] >> 4) & 7) + 1;
    if rank > 5 {
        return Err(format!("rank {rank}"));
    }
    let (code, tf32) = (((b[9] & 7) << 1) | (b[8] >> 7), b[10] & 1);
    let dtype = match DTYPE_CODES.iter().position(|&c| c == (code, tf32)) {
        Some(e) => e as c_int,
        None => return Err(format!("unknown data type code {code} (TF32 flag {tf32})")),
    };
    let (sw, atom) = ((b[9] >> 5) & 3, (b[10] >> 3) & 3);
    let swizzle = match (sw, atom) {
        (s, 0) => c_int::from(s),
        (3, a) => c_int::from(3 + a),
        _ => return Err(format!("swizzle {sw} with 128B atom {atom}")),
    };
    let hi = rd32(28);
    let a = EncodeArgs {
        dtype,
        rank,
        addr: u64::from_le_bytes(b[0..8].try_into().unwrap()),
        dims: (0..rank).map(|i| u64::from(rd32(32 + 4 * i)) + 1).collect(),
        strides: (0..rank - 1)
            .map(|i| (u64::from(rd32(12 + 4 * i)) << 4) | (u64::from((hi >> (4 * i)) & 15) << 36))
            .collect(),
        box_dim: (0..rank).map(|i| u32::from(b[55 + i]) + 1).collect(),
        estr: (0..rank)
            .map(|i| (((u32::from(b[52]) | (u32::from(b[53]) << 8)) >> (3 * i)) & 7) + 1)
            .collect(),
        interleave: c_int::from((b[9] >> 3) & 3),
        swizzle,
        l2: c_int::from((b[10] >> 1) & 3),
        oob: c_int::from(b[9] >> 7),
    };
    let mut c = [0u8; 64];
    c[0..8].copy_from_slice(&a.addr.to_le_bytes());
    c[8] = ((rank as u8 - 1) << 4) | ((code & 1) << 7);
    c[9] = (code >> 1) | ((a.interleave as u8) << 3) | (sw << 5) | ((a.oob as u8) << 7);
    c[10] = tf32 | ((a.l2 as u8) << 1) | (atom << 3);
    let mut hi = 0u32;
    for (i, &s) in a.strides.iter().enumerate() {
        c[12 + 4 * i..16 + 4 * i].copy_from_slice(&((s >> 4) as u32).to_le_bytes());
        hi |= (((s >> 36) & 15) as u32) << (4 * i);
    }
    c[28..32].copy_from_slice(&hi.to_le_bytes());
    let mut es = 0u32;
    for i in 0..rank {
        c[32 + 4 * i..36 + 4 * i].copy_from_slice(&((a.dims[i] - 1) as u32).to_le_bytes());
        es |= (a.estr[i] - 1) << (3 * i);
        c[55 + i] = (a.box_dim[i] - 1) as u8;
    }
    c[52..54].copy_from_slice(&(es as u16).to_le_bytes());
    for (i, &x) in c.iter().enumerate() {
        let mask = NOT_ARGUMENTS.iter().find(|&&(j, _)| j == i).map_or(0, |&(_, m)| m);
        if b[i] & !mask != x {
            return Err(format!(
                "byte {i} = {:#04x}, the decoded arguments give {x:#04x}: bits outside the known encode arguments \
                 (descriptor {})",
                b[i],
                to_hex(&b[..64])
            ));
        }
    }
    Ok(a)
}

fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}
fn to_hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn set_dirs() -> Option<Vec<String>> {
    let v = std::env::var("Q36K_CUTE_CHECK").ok()?;
    Some(v.split(':').filter(|s| !s.is_empty()).map(str::to_string).collect())
}

/// Every captured launch of every set is rebuilt: descriptors by encode arguments, other parameters byte for byte.
#[test]
fn parameters_match_generated_launchers() {
    let Some(dirs) = set_dirs() else {
        eprintln!("Q36K_CUTE_CHECK not set: CuTe DSL parameter check skipped");
        return;
    };
    assert!(
        !CUTE.sets.is_empty(),
        "no CuTe DSL blobs embedded (Q36K_CUTE=0 / Q36K_SKIP_FOREIGN build?)"
    );
    ensure_context().expect("CUDA context");
    let (mut n, mut forms, mut bad) = (0, std::collections::BTreeSet::new(), Vec::new());
    for dir in dirs {
        let set: Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{dir}/cute_set.json")).unwrap()).unwrap();
        let nsm = set["nsm"].as_i64().unwrap() as c_int;
        for line in std::fs::read_to_string(format!("{dir}/capture.jsonl")).unwrap().lines() {
            let r: Value = serde_json::from_str(line).unwrap();
            forms.insert(format!("{nsm}/{}", r["form"].as_str().unwrap()));
            bad.extend(check_record(nsm, &r));
            n += 1;
        }
    }
    for b in bad.iter().take(20) {
        eprintln!("{b}");
    }
    eprintln!(
        "cute check: {n} captured launches of {} forms x sets, {} mismatches",
        forms.len(),
        bad.len()
    );
    assert!(
        bad.is_empty(),
        "{} of {n} captured launches are not reproduced",
        bad.len()
    );
}

/// Every embedded form loads: cubin, kernel by name, parameter layout as in its manifest, load-time attributes.
#[test]
fn all_forms_load() {
    if set_dirs().is_none() {
        eprintln!("Q36K_CUTE_CHECK not set: CuTe DSL load check skipped");
        return;
    }
    let c = &*CUTE;
    let mut names: Vec<&String> = c.forms.keys().collect();
    names.sort();
    for f in &names {
        c.load(f).unwrap_or_else(|e| panic!("{f}: CUresult {e}"));
    }
    eprintln!("cute check: {} forms loaded", names.len());
    if crate::BUNDLE_SM == 107 {
        assert_eq!(names.len(), 168);
    }
}

/// The decoder inverts the running driver's `cuTensorMapEncodeTiled` over every value of every argument it decodes
/// (data types UINT8..16U4_ALIGN8B, ranks 1-5, swizzles incl. the 128B atoms, interleaves, L2 promotions, OOB fills;
/// strides with bits 36-39, distinct dims / box / element strides per mode). Combinations the driver rejects are
/// skipped, but every value must round-trip at least once.
#[test]
fn decoder_inverts_driver_encode() {
    if set_dirs().is_none() {
        eprintln!("Q36K_CUTE_CHECK not set: CUtensorMap decoder check skipped");
        return;
    }
    ensure_context().expect("CUDA context");
    // box[0]: 32 bytes of elements (16U4_ALIGN8B: 64 packed 4-bit elements)
    let box0 = [32u32, 16, 8, 8, 4, 4, 16, 8, 4, 16, 8, 8, 8, 64];
    let (mut ok, mut seen) = (0, std::collections::BTreeSet::new());
    for dtype in 0..=13 {
        for rank in 1..=5usize {
            for swizzle in 0..=6 {
                for interleave in 0..=2 {
                    for l2 in 0..=3 {
                        for oob in 0..=1 {
                            let a = EncodeArgs {
                                dtype,
                                rank,
                                addr: 0x7e12_3456_7800,
                                dims: [4096, 300, 7, 5, 3][..rank].to_vec(),
                                strides: [0x50_0000_0100, 0x60_0000_0200, 0x70_0000_0400, 0x80_0000_0800][..rank - 1]
                                    .to_vec(),
                                box_dim: [box0[dtype as usize], 8, 4, 2, 3][..rank].to_vec(),
                                estr: [1, 2, 3, 1, 2][..rank].to_vec(),
                                interleave,
                                swizzle,
                                l2,
                                oob,
                            };
                            let mut m = CUtensorMap::default();
                            let r = unsafe {
                                cuTensorMapEncodeTiled(
                                    &mut m,
                                    a.dtype,
                                    rank as u32,
                                    a.addr as *mut _,
                                    a.dims.as_ptr(),
                                    a.strides.as_ptr(),
                                    a.box_dim.as_ptr(),
                                    a.estr.as_ptr(),
                                    interleave,
                                    swizzle,
                                    l2,
                                    oob,
                                )
                            };
                            if r != CUDA_SUCCESS {
                                continue;
                            }
                            let b: Vec<u8> = m.opaque.iter().flat_map(|q| q.to_le_bytes()).collect();
                            assert_eq!(decode_tmap(&b), Ok(a.clone()), "driver descriptor {}", to_hex(&b));
                            ok += 1;
                            for (k, v) in [
                                ("dtype", dtype),
                                ("rank", rank as c_int),
                                ("swizzle", swizzle),
                                ("interleave", interleave),
                                ("l2", l2),
                                ("oob", oob),
                            ] {
                                seen.insert((k, v));
                            }
                        }
                    }
                }
            }
        }
    }
    let want = [
        ("dtype", 13),
        ("rank", 5),
        ("swizzle", 6),
        ("interleave", 2),
        ("l2", 3),
        ("oob", 1),
    ];
    for (k, max) in want {
        for v in if k == "rank" { 1 } else { 0 }..=max {
            assert!(seen.contains(&(k, v)), "no encodable descriptor with {k} = {v}");
        }
    }
    eprintln!("cute check: {ok} driver descriptors decoded to their encode arguments");
}

/// The check fails on an injected change of any encode argument of a captured descriptor (address, dims, strides,
/// box, element strides, data type, swizzle, L2 promotion, OOB fill, rank), of a bit no argument explains, of another
/// parameter or of the grid; and it ignores the bits that are no argument ([`NOT_ARGUMENTS`]) and bytes 64..127.
#[test]
fn injected_changes_fail() {
    let Some(dirs) = set_dirs() else {
        eprintln!("Q36K_CUTE_CHECK not set: CuTe DSL negative check skipped");
        return;
    };
    ensure_context().expect("CUDA context");
    let dir = &dirs[0];
    let set: Value = serde_json::from_str(&std::fs::read_to_string(format!("{dir}/cute_set.json")).unwrap()).unwrap();
    let nsm = set["nsm"].as_i64().unwrap() as c_int;
    let text = std::fs::read_to_string(format!("{dir}/capture.jsonl")).unwrap();
    let recs: Vec<Value> = text.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let mut checked = 0;
    // sm_103a sets export no MXFP8 GEMM tactics.
    let families: &[&str] = if crate::BUNDLE_SM == 107 {
        &["mx107_", "bf16_", "gdn_fi", "kf_v"]
    } else {
        &["bf16_", "gdn_fi", "kf_v"]
    };
    for &family in families {
        let r = recs
            .iter()
            .find(|r| r["form"].as_str().unwrap().starts_with(family))
            .unwrap();
        assert!(
            check_record(nsm, r).is_empty(),
            "{family}: the unchanged record must pass"
        );
        let d = CUTE.form(r["form"].as_str().unwrap()).unwrap();
        let t = d.tma.last().unwrap();
        let off = d.params[t.param].0;
        let other = (0..d.params.len()).find(|&i| d.params[i].1 == 4).unwrap();
        // (byte within the parameter block, xor, mismatches expected)
        let mut pokes = vec![
            (off + 1, 0x01, 1),                                 // address
            (off + 8, 0x10, 1),                                 // rank
            (off + 9, 0x02, 1),                                 // data type
            (off + 9, 0x20, 1),                                 // swizzle
            (off + 9, 0x08, 1),                                 // interleave
            (off + 9, 0x80, 1),                                 // OOB fill
            (off + 10, 0x02, 1),                                // L2 promotion
            (off + 10, 0x08, 1),                                // 128B swizzle atom
            (off + 12 + 4 * t.rank.saturating_sub(2), 0x01, 1), // last stride
            (off + 32, 0x01, 1),                                // dims[0]
            (off + 52, 0x01, 1),                                // element strides[0]
            (off + 55, 0x01, 1),                                // box[0]
            (off + 11, 0x01, 1),                                // a bit no argument explains
            (off + 60, 0x01, 1),                                // another
            (d.params[other].0, 0x01, 1),                       // a scalar parameter
            (off + 8, 0x0f, 0),                                 // not an argument: byte 8 bits 0-3
            (off + 10, 0x20, 0),                                // not an argument: byte 10 bit 5
        ];
        pokes.extend((64..128).map(|i| (off + i, 0xa5, 0))); // uninitialized in the CuTe DSL launcher
        for (at, x, want) in pokes {
            let mut p = r.clone();
            let mut b = hex(p["bytes"].as_str().unwrap());
            b[at] ^= x;
            p["bytes"] = Value::String(to_hex(&b));
            let got = check_record(nsm, &p);
            assert_eq!(got.len(), want, "{family}: byte {at} ^ {x:#04x}: {got:?}");
            checked += 1;
        }
        let mut p = r.clone();
        p["grid"][0] = Value::from(p["grid"][0].as_u64().unwrap() + 1);
        assert_eq!(check_record(nsm, &p).len(), 1, "{family}: grid");
    }
    eprintln!("cute check: {checked} injected parameter changes behave as expected");
}
