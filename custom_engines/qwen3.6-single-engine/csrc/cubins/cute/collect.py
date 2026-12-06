#!/usr/bin/env python3
"""Turn exported + captured CuTe DSL sets into the blobs crate::cute embeds.

  collect.py --blobs <blobs dir> <set dir> [<set dir> ...]     (each set captured by capture.py)

Writes under <blobs>/cute/:
  <form>.cubin   the cubin of each export form (mx107_t<i> / mx107_n<i>, bf16_t<i> / bf16_n<i>, gdn_fi1/2, kf_v<id>),
                 taken from the fatbin the export's .o embeds (its only member). The device code does not depend on
                 the SM count, so a form has one cubin for every set; differing cubins across sets are an error.
  forms.json     per form the constants of its launches, read from the probe capture (first case): kernel name,
                 parameter layout, block, cluster, dynamic smem, PDL value, the load-time function attributes and per
                 TMA descriptor parameter its encode arguments except address / dims / strides (decoded from the
                 descriptor bytes the CuTe DSL encoder wrote; crate::cute passes them to cuTensorMapEncodeTiled and
                 stores the driver's descriptor as is). The Rust check (cute::check) decodes every captured
                 descriptor into all its encode arguments and compares them with the ones Rust passes.
  sets.json      per SM count the host constants: the set's arch (sm_107a / sm_103a), MXFP8 and BF16 GEMM tactic
                 tables + max CTAs per tactic (saturating capture), GDN tensormap workspace bytes + grid caps, KF set
                 constants + variant ids + grids ("kf" absent in a set without KF attention; an sm_103a set's
                 "gemm" is empty). Every set must be of arch sm_<Q36K_CUBIN_ARCH> (default 107a; <set>/ARCH, absent = sm_107a).
Files are rewritten only when their content changes.
"""
import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

# CUtensorMap byte positions (runs/p2-cutedsl-abi: src/tmap_probe.c against cuTensorMapEncodeTiled; the Rust check's
# decode_tmap is the complete decoder and verifies these fields). Data type: (code, TF32 flag) -> CUtensorMapDataType
# (code = byte 8 bit 7 | byte 9 bits 0-2 << 1, TF32 flag = byte 10 bit 0; as the Rust check's DTYPE_CODES).
DT_CODE_TO_ENUM = {(0, 0): 0, (1, 0): 1, (2, 0): 2, (3, 0): 3, (4, 0): 4, (5, 0): 5, (6, 0): 6, (7, 0): 7, (9, 0): 8,
                   (10, 0): 9, (8, 0): 10, (7, 1): 11, (8, 1): 12, (11, 0): 13}


def decode_tmap(b):
    """cuTensorMapEncodeTiled arguments other than address / dims / strides encoded in a descriptor."""
    rank = ((b[8] >> 4) & 7) + 1
    code = (((b[9] & 7) << 1) | (b[8] >> 7), b[10] & 1)
    if code not in DT_CODE_TO_ENUM:
        raise ValueError(f"unknown CUtensorMap data type code {code}")
    sw, atom = (b[9] >> 5) & 3, (b[10] >> 3) & 3  # 128B_ATOM_* swizzles: 128B (3) + the atom in byte 10
    if atom and sw != 3:
        raise ValueError(f"CUtensorMap swizzle {sw} with 128B atom {atom}")
    es = b[52] | (b[53] << 8)
    return {"rank": rank, "dtype": DT_CODE_TO_ENUM[code], "interleave": (b[9] >> 3) & 3, "swizzle": sw + atom,
            "oob": b[9] >> 7, "l2": (b[10] >> 1) & 3,
            "box": [b[55 + i] + 1 for i in range(rank)], "estr": [((es >> (3 * i)) & 7) + 1 for i in range(rank)]}


def elf_symbol_bytes(path, name):
    """Bytes of symbol `name` in an ELF64 relocatable object (the fatbin the CuTe DSL export embeds)."""
    d = open(path, "rb").read()
    shoff, = struct.unpack_from("<Q", d, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", d, 0x3A)
    sh = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize) for i in range(shnum)]
    for s in sh:
        if s[1] != 2:  # SHT_SYMTAB
            continue
        strtab = sh[s[6]]
        for off in range(s[4], s[4] + s[5], 24):
            st_name, _, _, shndx, value, size = struct.unpack_from("<IBBHQQ", d, off)
            p = strtab[4] + st_name
            nm = d[p:d.index(b"\0", p)].decode()
            if nm == name:
                sec = sh[shndx]
                return d[sec[4] + value:sec[4] + value + size]
    raise KeyError(f"{path}: no symbol {name}")


def cubin_of(obj):
    fat = elf_symbol_bytes(obj, "kernels_binary")
    with tempfile.TemporaryDirectory() as t:
        open(os.path.join(t, "k.fatbin"), "wb").write(fat)
        subprocess.run(["cuobjdump", "-xelf", "all", "k.fatbin"], cwd=t, check=True, stdout=subprocess.DEVNULL)
        cubins = [f for f in os.listdir(t) if f.endswith(".cubin")]
        if len(cubins) != 1:
            raise ValueError(f"{obj}: {len(cubins)} cubins in the embedded fatbin")
        return open(os.path.join(t, cubins[0]), "rb").read()


def write_if_changed(path, data):
    if os.path.exists(path) and open(path, "rb").read() == data:
        return
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


def tactic_tuple(name):
    m = re.fullmatch(r"cutedsl_sm107_mxfp8_t(\d+)x(\d+)_c(\d+)x(\d+)_swap([01])_i(\d+)", name)
    return {"tile_m": int(m[1]), "tile_n": int(m[2]), "cluster_m": int(m[3]), "cluster_n": int(m[4]),
            "swap": m[5] == "1", "inst_m": int(m[6])}


def form_constants(rec):
    attrs = rec["attrs"]
    ids = [a[0] for a in attrs]
    if ids != [6, 4, 2]:  # PSS, cluster dimension, cooperative (runtime ids)
        raise ValueError(f"{rec['form']}: launch attribute list {attrs}")
    b = bytes.fromhex(rec["bytes"])
    tma = []
    for i, (off, size) in enumerate(rec["params"]):
        if size == 128:
            t = decode_tmap(b[off:off + 128])
            t["param"] = i
            tma.append(t)
    return {"kernel": rec["kernel"], "params": rec["params"], "block": rec["block"], "cluster": attrs[1][1:4],
            "smem": rec["smem"], "pdl": attrs[0][1], "cooperative": attrs[2][1], "load_attrs": rec["load_attrs"],
            "tma": tma}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blobs", required=True)
    ap.add_argument("sets", nargs="+")
    args = ap.parse_args()
    out = os.path.join(args.blobs, "cute")
    os.makedirs(out, exist_ok=True)
    forms, cubins, sets = {}, {}, []
    for sd in args.sets:
        s = json.load(open(os.path.join(sd, "cute_set.json")))
        nsm = s["nsm"]
        p = os.path.join(sd, "ARCH")
        arch = open(p).read().strip() if os.path.exists(p) else "sm_107a"
        want = "sm_" + os.environ.get("Q36K_CUBIN_ARCH", "107a")
        if arch != want:
            sys.exit(f"cute: {sd} is a {arch} set, the bundle is {want}")
        recs = [json.loads(l) for l in open(os.path.join(sd, "capture.jsonl"))]
        by_form = {}
        for r in recs:
            by_form.setdefault(r["form"], []).append(r)
        # cubins and form constants
        objs = {}
        for t in s["gemm"]["tactics"]:
            for letter in "tn":
                objs[f"mx107_{letter}{t['tactic']}"] = os.path.join(sd, "gemm_cute", t[letter] + ".o")
        for t in s["bf16"]["tactics"]:
            for letter in "tn":
                objs[f"bf16_{letter}{t['tactic']}"] = os.path.join(sd, "gemm_bf16", t[letter] + ".o")
        for vs, p in s["gdn"]["forms"].items():
            objs[f"gdn_fi{vs}"] = os.path.join(sd, "gdn_fi", p + ".o")
        for v in s["kf"]["variants"] if "kf" in s else []:
            objs[f"kf_v{v}"] = os.path.join(sd, "attn_kf", f"kf_sm{nsm}_v{v}.o")
        for form, obj in objs.items():
            cub = cubin_of(obj)
            if form in cubins and cubins[form] != cub:
                sys.exit(f"cute: {form}: the sm{nsm} cubin differs from another set's (re-export every set from the "
                         f"same sources)")
            cubins[form] = cub
            c = form_constants(by_form[form][0])
            if form.startswith("mx107_"):
                t = next(t for t in s["gemm"]["tactics"] if t["tactic"] == int(form[7:]))
                c["gemm"] = dict(tactic_tuple(t["name"]), name=t["name"], tactic=t["tactic"])
            elif form.startswith("bf16_"):
                t = next(t for t in s["bf16"]["tactics"] if t["tactic"] == int(form[6:]))
                c["bf16"] = {x: t[x] for x in ("name", "tactic", "tile_m", "tile_n", "cluster_m", "cluster_n", "two_cta",
                                               "swap", "raster", "split_k")}
            elif form.startswith("gdn_fi"):
                c["gdn"] = {"v_split": int(form[6:])}
            else:
                c["kf"] = {"variant": int(form[4:])}
            if form in forms and forms[form] != c:
                sys.exit(f"cute: {form}: launch constants differ between sets: {forms[form]} vs {c}")
            forms[form] = c
        # host constants of the set
        gemm = []
        for t in s["gemm"]["tactics"]:
            caps = set()
            for letter in "tn":
                r = by_form[f"mx107_{letter}{t['tactic']}"][-1]  # the saturating case
                caps.add(r["grid"][0] * r["grid"][1] * r["grid"][2])
            if len(caps) != 1:
                sys.exit(f"cute: sm{nsm} tactic {t['tactic']}: PDL / non-PDL grid caps differ {caps}")
            gemm.append({"name": t["name"], "swap": t["swap"], "t": f"mx107_t{t['tactic']}",
                         "n": f"mx107_n{t['tactic']}", "max_ctas": caps.pop()})
        bf16 = []
        for t in s["bf16"]["tactics"]:
            caps = {r["grid"][0] * r["grid"][1] * r["grid"][2] for r in (by_form[f"bf16_{x}{t['tactic']}"][-1]
                                                                         for x in "tn")}
            if len(caps) != 1:
                sys.exit(f"cute: sm{nsm} BF16 tactic {t['tactic']}: PDL / non-PDL grid caps differ {caps}")
            bf16.append({"name": t["name"], "t": f"bf16_t{t['tactic']}", "n": f"bf16_n{t['tactic']}",
                         "max_ctas": caps.pop()})
        gdn = {"ws_bytes": s["gdn"]["ws_bytes"],
               "grid_cap": {vs: by_form[f"gdn_fi{vs}"][-1]["grid"][0] for vs in s["gdn"]["forms"]}}
        st = {"nsm": nsm, "gemm": gemm, "bf16": bf16, "gdn": gdn}
        if "kf" in s:
            kf = {k: s["kf"][k] for k in ("nsm", "maxp", "nslot_cap", "mrow", "plan_f", "mrg_f")}
            kf["variants"] = []
            for v in s["kf"]["variants"]:
                grids = {r["grid"][0] for r in by_form[f"kf_v{v}"]}
                if len(grids) != 1:
                    sys.exit(f"cute: sm{nsm} kf_v{v}: grid depends on the call {grids}")
                kf["variants"].append({"id": v, "form": f"kf_v{v}", "grid": grids.pop()})
            st["kf"] = kf
        st["arch"] = arch
        sets.append(st)
    nsms = [s["nsm"] for s in sets]
    if len(set(nsms)) != len(nsms):
        sys.exit(f"cute: two sets for one SM count: {nsms}")
    for form, cub in cubins.items():
        write_if_changed(os.path.join(out, form + ".cubin"), cub)
    for f in os.listdir(out):  # drop forms no set has any more
        if f.endswith(".cubin") and f[:-6] not in cubins:
            os.remove(os.path.join(out, f))
    write_if_changed(os.path.join(out, "forms.json"), json.dumps(forms, indent=1, sort_keys=True).encode())
    write_if_changed(os.path.join(out, "sets.json"), json.dumps(sets, indent=1).encode())
    h = hashlib.sha256(b"".join(cubins[f] for f in sorted(cubins))).hexdigest()[:16]
    print(f"cute: {len(cubins)} cubins (sha256 {h}), sets for {nsms} SMs -> {out}")


if __name__ == "__main__":
    main()
