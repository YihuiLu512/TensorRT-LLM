#!/usr/bin/env python3
"""Capture the generated CuTe DSL launchers of one exported set (csrc/cubins/cute/export_set.sh layout:
<set>/{attn_kf,gdn_fi,gemm_cute,gemm_bf16}, the kernels of its arch: a sm_103a set has no gemm_cute).

  capture.py <set dir> [--out <set dir>/capture.jsonl]

Links every export of the set with cap.c into one program that calls each generated wrapper the way the former C++
glue did (csrc/gemm/mxfp8_cute.cpp, csrc/gdn/gdn_fi.cpp, export.py LAUNCH_TEMPLATE of csrc/attn; the Rust launchers of
crate::cute replace it) at several problem shapes with fake pointers, without launching anything, and writes one JSON
line per launch: the case (the C++ glue's
arguments), kernel name, grid, block, dynamic smem, launch attributes, load-time function attributes, parameter
layout and parameter bytes. Also writes <set dir>/cute_set.json (the set's arch, forms and constants from the
generated .inc files; a set without gemm_cute has no MXFP8 tactics, one without attn_kf no "kf"). collect.py turns
the captures into the manifests crate::cute embeds; the Rust check
(cute::check, csrc/cubins/cute/check.sh) rebuilds every captured parameter buffer and compares.
Needs a GPU of the set's arch (the modules load) and the CuTe DSL runtime (dev image); no GPU time is used.
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
POOL_SLOTS = 1 << 20

# GEMM problems (q36k m, n, k of the former mxfp8_cute.cpp launch()): the first one is the manifest probe; the last saturates
# every persistent grid (gives max_active_clusters x cluster size).
GEMM_CASES = [(64, 256, 256), (160, 2048, 1024), (416, 2816, 768), (32, 512, 2048), (1024, 4096, 2048),
              (8192, 2048, 512), (96, 4096, 4096), (16384, 16384, 256)]
# BF16 GEMM problems (crate::gemm::bf16 m, n, k, ldx, ldy): the first one is the manifest probe; strided X / Y among
# them; the last saturates every persistent grid.
BF16_CASES = [(64, 256, 2048, 2048, 256), (13, 64, 2048, 2048, 64), (100, 2048, 4096, 8192, 2048),
              (1024, 248320, 2048, 2048, 248320), (777, 256, 2048, 2056, 264), (5, 248320, 2048, 4096, 248328),
              (16384, 16384, 256, 256, 16384)]
# GDN: (T, n, in_stride, out_stride, ck_stride, ck_idx_len, ck_every); the last one saturates the grid.
GDN_CASES = [(64, 1, 524288, 524288, 524288, 2, 128), (1270, 3, 528384, 532480, 524288, 12, 128),
             (5112, 8, 524288, 524288, 524288, 50, 1 << 30), (2810, 8, 524288, 540672, 524288, 30, 128),
             (16000, 16, 524288, 524288, 528384, 160, 128)]
# KF: (ntok, npage, nreq, nwork, nbins, nslot, nmrg, nmbin, scale_log2, out_scale)
# (scales exactly representable, so that the JSON round trip of the case is exact)
KF_CASES = [(16, 9, 1, 6, 105, 12, 3, 209, 0.09375, 1.0), (812, 18, 2, 52, 105, 1, 1, 209, 0.09375, 1.0),
            (8192, 112, 2, 512, 209, 1, 1, 209, 0.0625, 0.5), (3000, 940, 1, 416, 105, 832, 104, 105, 0.125, 1.0)]

PTR = {n: 0x7E0000000000 + i * 0x100000000 for i, n in enumerate(
    ["y", "xq", "xsf", "wq", "wsf", "alpha", "q", "k", "v", "gate", "beta", "o", "bounds", "in_pool", "out_pool",
     "slots", "ck_pool", "ck_idx", "ws", "kv", "bt", "out", "plan", "bins", "po", "pml", "mrg", "mbin", "cnt", "x", "w"])}


def parse_set(set_dir):
    nsm = int(re.search(r"sm(\d+)$", os.path.normpath(set_dir)).group(1))
    s = {"nsm": nsm, "dir": os.path.abspath(set_dir)}
    tactics = []
    mx = os.path.join(set_dir, "gemm_cute", "mx107_dispatch.inc")
    if os.path.exists(mx):
        inc = open(mx).read()
        for m in re.finditer(r'\{"(\w+)", (true|false), (mx107_sm\d+_t(\d+))_load, \w+, (mx107_sm\d+_n\d+)_load', inc):
            tactics.append({"name": m.group(1), "swap": m.group(2) == "true", "t": m.group(3), "n": m.group(5),
                            "tactic": int(m.group(4))})
    s["gemm"] = {"tactics": tactics}
    bt = json.load(open(os.path.join(set_dir, "gemm_bf16", "bf16_tactics.json")))
    assert bt["nsm"] == nsm, bt["nsm"]
    s["bf16"] = {"tactics": bt["tactics"]}
    inc = open(os.path.join(set_dir, "gdn_fi", "gdn_fi.inc")).read()
    m = re.search(r"Q36K_GDN_FI_SET\((\d+), (\d+)\)", inc)
    assert int(m.group(1)) == nsm, inc
    s["gdn"] = {"ws_bytes": int(m.group(2)), "forms": {vs: f"gdn_fi{vs}_sm{nsm}_kernel" for vs in (1, 2)}}
    kfi = os.path.join(set_dir, "attn_kf", "kf_dispatch.inc")
    if os.path.exists(kfi):
        inc = open(kfi).read()
        m = re.search(r"kKfSet_sm\d+ = \{(\d+), (\d+), (\d+), (\d+), (\d+), (\d+), kKfVariants_sm\d+, (\d+)\}", inc)
        k = [int(x) for x in m.groups()]
        variants = [int(v) for v in re.findall(r"\{(\d+), q36k_kf_sm\d+_v\d+_load", inc)]
        assert k[0] == nsm and len(variants) == k[6], (k, len(variants))
        s["kf"] = {"nsm": k[0], "maxp": k[1], "nslot_cap": k[2], "mrow": k[3], "plan_f": k[4], "mrg_f": k[5],
                   "variants": variants}
    s["arch"] = set_arch(set_dir)
    return s


def set_arch(set_dir):
    """The arch of a set (export_set.sh: <set>/ARCH; a set without it is sm_107a)."""
    p = os.path.join(set_dir, "ARCH")
    return open(p).read().strip() if os.path.exists(p) else "sm_107a"


def gen_c(s):
    nsm = s["nsm"]
    out = ['#include <stdio.h>', '#include <stdint.h>', '#include <cuda_runtime.h>',
           'void cap_begin(FILE* out, const char* form, const char* case_json);']
    calls = []
    for t in s["gemm"]["tactics"]:
        for p, letter in ((t["t"], "t"), (t["n"], "n")):
            out.append(f'#include "{p}.h"')
            form = f"mx107_{letter}{t['tactic']}"
            body = [f"static void cap_{p}(void) {{", f"  static q36k_{p}_Kernel_Module_t mod;",
                    f"  q36k_{p}_Kernel_Module_Load(&mod);", "  char cj[1024];"]
            for ci, (m, n, k) in enumerate(GEMM_CASES):
                sw = 1 if t["swap"] else 0
                d = ci * 0x1000
                y, xq, xsf, wq, wsf, al = (PTR[x] + d for x in ("y", "xq", "xsf", "wq", "wsf", "alpha"))
                km, kn = (n, m) if sw else (m, n)
                a, b = (wq, xq) if sw else (xq, wq)
                asf, bsf = (wsf, xsf) if sw else (xsf, wsf)
                case = json.dumps({"m": m, "n": n, "k": k, "y": y, "xq": xq, "xsf": xsf, "wq": wq, "wsf": wsf,
                                   "alpha": al}).replace('"', '\\"')
                body += [f'  snprintf(cj, sizeof cj, "{case}");', f'  cap_begin(stdout, "{form}", cj);',
                         "  {", f"    q36k_{p}_Tensor_alpha_tensor_t al = {{(void*){al:#x}ull}};",
                         f"    cute_dsl_q36k_{p}_wrapper(&mod, {km}, {kn}, {k}, {(km + 127) // 128}, {(kn + 127) // 128}, "
                         f"{(k // 32 + 3) // 4}, (void*){a:#x}ull, (void*){b:#x}ull, (void*){asf:#x}ull, "
                         f"(void*){bsf:#x}ull, (void*){y:#x}ull, &al, 0, (cudaStream_t)0);", "  }"]
            body.append("}")
            out += body
            calls.append(f"cap_{p}();")
    for t in s["bf16"]["tactics"]:
        for p, letter in ((t["t"], "t"), (t["n"], "n")):
            out.append(f'#include "{p}.h"')
            form = f"bf16_{letter}{t['tactic']}"
            body = [f"static void cap_{p}(void) {{", f"  static q36k_{p}_Kernel_Module_t mod;",
                    f"  q36k_{p}_Kernel_Module_Load(&mod);", "  char cj[1024];"]
            for ci, (m, n, k, ldx, ldy) in enumerate(BF16_CASES):
                d = ci * 0x1000
                y, x, w = (PTR[v] + d for v in ("y", "x", "w"))
                case = json.dumps({"m": m, "n": n, "k": k, "ldx": ldx, "ldy": ldy, "y": y, "x": x, "w": w}).replace(
                    '"', '\\"')
                body += [f'  snprintf(cj, sizeof cj, "{case}");', f'  cap_begin(stdout, "{form}", cj);',
                         f"  cute_dsl_q36k_{p}_wrapper(&mod, {m}, {n}, {k}, {ldx}, {ldy}, (void*){x:#x}ull, "
                         f"(void*){w:#x}ull, (void*){y:#x}ull, (cudaStream_t)0);"]
            body.append("}")
            out += body
            calls.append(f"cap_{p}();")
    for vs, p in s["gdn"]["forms"].items():
        out.append(f'#include "{p}.h"')
        P = f"q36k_gdn_fi{vs}_sm{nsm}"
        body = [f"static void cap_{p}(void) {{", f"  static {P}_Kernel_Module_t mod;", f"  {P}_Kernel_Module_Load(&mod);",
                "  char cj[2048];"]
        for ci, (T, n, ins, outs, cks, cklen, ckev) in enumerate(GDN_CASES):
            d = ci * 0x1000
            pt = {x: PTR[x] + d for x in ("q", "k", "v", "gate", "beta", "o", "bounds", "in_pool", "out_pool",
                                           "slots", "ck_pool", "ck_idx", "ws")}
            case = dict(pt, T=T, n=n, in_stride=ins, out_stride=outs, ck_stride=cks, ck_idx_len=cklen,
                        ck_every=ckev, v_split=vs)
            cs = json.dumps(case).replace('"', '\\"')
            body += [f'  snprintf(cj, sizeof cj, "{cs}");', f'  cap_begin(stdout, "gdn_fi{vs}", cj);', "  {"]
            for nm, key in (("q", "q"), ("k", "k"), ("v", "v"), ("gate", "gate"), ("beta", "beta"), ("o", "o")):
                body.append(f"    {P}_Tensor_{nm}_t t_{nm} = {{(void*){pt[key]:#x}ull, {{{T}}}}};")
            body += [f"    {P}_Tensor_cu_seqlens_t t_cu = {{(void*){pt['bounds']:#x}ull, {{{2 * n}}}}};",
                     f"    {P}_Tensor_s_in_t t_si = {{(void*){pt['in_pool']:#x}ull, {{{POOL_SLOTS}, 32, 128, 128}}, "
                     f"{{{ins}, 16384, 128}}}};",
                     f"    {P}_Tensor_s_out_t t_so = {{(void*){pt['out_pool']:#x}ull, {{{POOL_SLOTS}, 32, 128, 128}}, "
                     f"{{{outs}, 16384, 128}}}};",
                     f"    {P}_Tensor_s_indices_t t_idx = {{(void*){pt['slots']:#x}ull, {{{2 * n}}}}};",
                     f"    {P}_Tensor_s_checkpoints_t t_ck = {{(void*){pt['ck_pool']:#x}ull, {{{POOL_SLOTS}, 32, 128, "
                     f"128}}, {{{cks}, 16384, 128}}}};",
                     f"    {P}_Tensor_cu_checkpoints_t t_cki = {{(void*){pt['ck_idx']:#x}ull, {{{cklen}}}}};",
                     f"    {P}_Tensor_tensormap_workspace_t t_ws = {{(void*){pt['ws']:#x}ull}};",
                     f"    cute_dsl_{P}_wrapper(&mod, &t_q, &t_k, &t_v, &t_gate, &t_beta, &t_o, &t_cu, &t_si, &t_so, "
                     f"&t_idx, &t_ck, &t_cki, {ckev}, 1.0f, &t_ws, (cudaStream_t)0);", "  }"]
        body.append("}")
        out += body
        calls.append(f"cap_{p}();")
    for v in s["kf"]["variants"] if "kf" in s else []:
        kf = s["kf"]
        p = f"kf_sm{nsm}_v{v}"
        P = f"q36k_{p}"
        out.append(f'#include "{p}.h"')
        body = [f"static void cap_{p}(void) {{", f"  static {P}_Kernel_Module_t mod;", f"  {P}_Kernel_Module_Load(&mod);",
                "  char cj[2048];"]
        mx, pf, mf, mr = kf["maxp"], kf["plan_f"], kf["mrg_f"], kf["mrow"]
        for ci, (ntok, npage, nreq, nwork, nbins, nslot, nmrg, nmbin, sl, osc) in enumerate(KF_CASES):
            d = ci * 0x1000
            pt = {x: PTR[x] + d for x in ("q", "kv", "bt", "out", "plan", "bins", "po", "pml", "mrg", "mbin")}
            cnt = PTR["cnt"] + d
            case = dict(pt, ntok=ntok, npage=npage, nreq=nreq, nwork=nwork, nbins=nbins, nslot=nslot, nmrg=nmrg,
                        nmbin=nmbin, cnt_base=cnt, scale_log2=sl, out_scale=osc, variant=v)
            cs = json.dumps(case).replace('"', '\\"')
            body += [f'  snprintf(cj, sizeof cj, "{cs}");', f'  cap_begin(stdout, "kf_v{v}", cj);', "  {",
                     f"    {P}_Tensor_rQ_t rQ = {{(void*){pt['q']:#x}ull, {{{ntok}, 16, 256}}, {{16 * 256, 256}}}};",
                     f"    {P}_Tensor_rKV_t rKV = {{(void*){pt['kv']:#x}ull, {{{npage}, 2, 128, 512}}, "
                     f"{{2 * 128 * 512, 128 * 512, 512}}}};",
                     f"    {P}_Tensor_rBT_t rBT = {{(void*){pt['bt']:#x}ull, {{{nreq}, {mx}}}, {{{mx}}}}};",
                     f"    {P}_Tensor_rO_t rO = {{(void*){pt['out']:#x}ull, {{{ntok}, 16, 256}}, {{16 * 256, 256}}}};",
                     f"    {P}_Tensor_rPlan_t rPlan = {{(void*){pt['plan']:#x}ull, {{{nwork}, {pf}}}, {{{pf}}}}};",
                     f"    {P}_Tensor_rBin_t rBin = {{(void*){pt['bins']:#x}ull, {{{nbins}}}}};",
                     f"    {P}_Tensor_rPO_t rPO = {{(void*){pt['po']:#x}ull, {{{nslot}, 256, {mr}}}, {{256 * {mr}, {mr}}}}};",
                     f"    {P}_Tensor_rPML_t rPML = {{(void*){pt['pml']:#x}ull, {{{nslot}, 2, {mr}}}, {{2 * {mr}, {mr}}}}};",
                     f"    {P}_Tensor_rMrg_t rMrg = {{(void*){pt['mrg']:#x}ull, {{{nmrg}, {mf}}}, {{{mf}}}}};",
                     f"    {P}_Tensor_rMBin_t rMBin = {{(void*){pt['mbin']:#x}ull, {{{nmbin}}}}};",
                     f"    cute_dsl_{P}_wrapper(&mod, &rQ, &rKV, &rBT, &rO, &rPlan, &rBin, &rPO, &rPML, &rMrg, &rMBin, "
                     f"{cnt:#x}ll, {sl}f, {osc}f, {nwork}, {nslot}, (cudaStream_t)0);", "  }"]
        body.append("}")
        out += body
        calls.append(f"cap_{p}();")
    out.append("int main(void) {")
    out += ["  " + c for c in calls]
    out += ["  return 0;", "}"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set_dir")
    ap.add_argument("--out")
    args = ap.parse_args()
    sd = os.path.abspath(args.set_dir)
    s = parse_set(sd)
    with open(os.path.join(sd, "cute_set.json"), "w") as f:
        json.dump(s, f, indent=1)
    work = os.path.join(sd, "capture")
    os.makedirs(work, exist_ok=True)
    src = os.path.join(work, "capture.c")
    with open(src, "w") as f:
        f.write(gen_c(s))
    libdir = subprocess.check_output([sys.executable, "-m", "cutlass.cute.export.aot_config", "--libdir"],
                                     text=True).strip()
    cuda = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    objs = []
    subs = [x for x in ("gemm_cute", "gemm_bf16", "gdn_fi", "attn_kf") if os.path.isdir(os.path.join(sd, x))]
    for sub in subs:
        d = os.path.join(sd, sub)
        objs += sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".o"))
    wrap = [f"-Wl,--wrap={w}" for w in ("cudaLaunchKernelExC", "cudaLibraryGetKernel", "cudaFuncSetAttribute",
                                         "cudaKernelSetAttributeForDevice")]
    exe = os.path.join(work, "capture")
    cmd = (["gcc", "-O0", "-w", f"-I{cuda}/include"]
           + [f"-I{os.path.join(sd, x)}" for x in subs]
           + ["-o", exe, src, os.path.join(HERE, "cap.c")] + objs
           + [os.path.join(libdir, "libcuda_dialect_runtime_static.a")] + wrap
           + [f"-L{cuda}/lib64", "-lcudart", "-lcuda", "-ldl", "-lpthread", "-lm"])
    subprocess.run(cmd, check=True)
    out = args.out or os.path.join(sd, "capture.jsonl")
    with open(out + ".tmp", "w") as f:
        subprocess.run([exe], check=True, stdout=f, env=dict(os.environ, CUTE_CAPTURE_LAUNCH="0"))
    n = sum(1 for _ in open(out + ".tmp"))
    expect = (len(s["gemm"]["tactics"]) * 2 * len(GEMM_CASES) + len(s["bf16"]["tactics"]) * 2 * len(BF16_CASES)
              + 2 * len(GDN_CASES)
              + len(s["kf"]["variants"] if "kf" in s else []) * len(KF_CASES))
    if n != expect:
        sys.exit(f"capture: {n} launches captured, expected {expect}")
    os.replace(out + ".tmp", out)
    print(f"cute capture: {n} launches of sm{s['nsm']} -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
