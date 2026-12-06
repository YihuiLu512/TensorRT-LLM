#!/usr/bin/env python3
"""Filter a trtllm-gen ``flashinferMetaInfo.h`` kernel manifest down to the kernels q36k uses.

The FlashInfer 0.7.4 manifests list every Blackwell + Rubin cubin (8350 batched-GEMM: 4130 Sm107a, 4130 Sm100f,
90 Sm103a; 186 dense-GEMM: 93 Sm107a, 93 Sm100f). q36k only dispatches sm_107a kernels with MXFP8 activations, so
we keep:

  gemm: Sm107a, A = B = MxE4m3, C = Bfloat16, transposeMmaOutput, MajorK A          (dense GEMM)
  bmm:  Sm107a, A (expert weights) = MxE4m3 or MxE2m1, B = MxE4m3, shuffled MajorK A, dynamic batch,
        epilogueTileM 128, clusterZ 1, no Mn bias / per-token SF / DeepSeek FP8 / eltwise act, tileN in
        {8..256 powers of 2} and
          FC1: C = MxE4m3, routed activations, fused SwiGlu
          FC2: C = Bfloat16, no routing, no fused activation
        (mirrors the option filter of TrtllmGenBatchedGemmRunner for the MxE4m3 x MxE4m3 and the
        MxE2m1 x MxE4m3 MoE runners).

Bundle arch 103a (GB300, sm_103a): the same configs, each Sm107a kernel replaced by its Sm100f twin: the Sm100f
entry whose options equal the Sm107a entry's in every field but mMmaK (the sm_107a MoE kernels of the BMM pack
8ee50456 use Rubin's 2x MMA-K, `_m...x64_` in the name, their Sm100f builds MMA-K 32, `_m...x32_`; the dense-GEMM
twins are equal in every field). The twin must be unique and its name must equal the Sm107a name up to the arch
suffix and the MMA-K of the `_m<M>x<N>x<K>_` token. A missing twin is an error. The packs' Sm103a builds (90
MxE2m1 x Bfloat16 batched GEMMs in 8ee50456) match none of the kept configs; the filter checks that and reports it.

Writes the filtered header (``ListLen`` updated) and appends ``<kind> <CubinName> <sha256>`` lines to
the cubin list consumed by csrc/cubins/collect/fimoe.sh. Run once when re-vendoring; outputs are committed.

usage: filter_metainfo.py {gemm|bmm} <flashinferMetaInfo.h> <out.h> <cubins.txt> [107a|103a]
"""
import re
import sys

ENTRY_START = re.compile(r"^\{nullptr, 0, ")
ENTRY_END = re.compile(r"^\s*\}, gemm::SmVersion::(Sm\w+)\},\s*$")
LIST_LEN = re.compile(r"^(\s*static constexpr size_t \w*ListLen = )\d+(;.*)$")
LIST_START = re.compile(r"^static const \S+ (tllmGenBatchedGemmList|tllmGenGemmList)\[\] = \{")
FIELD = re.compile(r"/\* (m\w+) \*/ ([^\n,]+(?:\([^)]*\))?)")
MMA_K = re.compile(r"(_m\d+x\d+x)\d+_")


def twin_key(fields):
    """The config of an entry up to its MMA-K (the field the Sm107a and Sm100f builds of a config may differ in)."""
    return tuple(sorted((k, v) for k, v in fields.items() if k != "mMmaK"))


def name_stem(name):
    """A kernel name without arch suffix and MMA-K."""
    return MMA_K.sub(r"\g<1>K_", re.sub(r"_sm\d+[af]$", "", name))


MXE4M3 = "trtllm::gen::Dtype(17827853)"
MXE2M1 = "trtllm::gen::Dtype(17826828)"
BF16 = "trtllm::gen::Dtype(1052672)"
TILES = {"8", "16", "32", "64", "128", "256"}


def keep_gemm(f):
    return (f["mDtypeA"] == MXE4M3 and f["mDtypeB"] == MXE4M3 and f["mDtypeC"] == BF16
            and f["mTransposeMmaOutput"] == "1" and f["mLayoutA"] == "gemm::MatrixLayout(0)")


def keep_bmm(f):
    common = (f["mDtypeA"] in (MXE4M3, MXE2M1) and f["mDtypeB"] == MXE4M3
              and f["mTransposeMmaOutput"] == "1" and f["mUseShuffledMatrix"] == "1"
              and f["mLayoutA"] == "gemm::MatrixLayout(0)" and f["mIsStaticBatch"] == "0"
              and f["mEpilogueTileM"] == "128" and f["mClusterDimZ"] == "1"
              and f["mBiasType"] != "gemm::BiasType(3)" and f["mEltwiseActType"].endswith("(0)")
              and f["mUsePerTokenSfA"] == "0" and f["mUsePerTokenSfB"] == "0"
              and f["mUseDeepSeekFp8"] == "0" and f["mTileN"] in TILES)
    if not common:
        return False
    routed = f["mRouteImpl"] != "batchedGemm::RouteImpl(0)"
    fc1 = (f["mDtypeC"] == MXE4M3 and routed and f["mFusedAct"] == "1"
           and f["mActType"] == "gemmGatedAct::ActType(0)")
    fc2 = f["mDtypeC"] == BF16 and not routed and f["mFusedAct"] == "0"
    return fc1 or fc2


def main():
    kind, src, dst, cubins = sys.argv[1:5]
    arch = sys.argv[5] if len(sys.argv) > 5 else "107a"
    keep_fn = {"gemm": keep_gemm, "bmm": keep_bmm}[kind]
    # out: header lines; list entries as (sm, name, sha, lines, selected) tuples.
    out, entry, entries = [], [], []
    in_list = False
    for line in open(src).read().split("\n"):
        if entry:
            entry.append(line)
            m = ENTRY_END.match(line)
            if m:
                fields = dict(FIELD.findall("\n".join(entry)))
                name, sha = re.findall(r'"([^"]*)"', entry[0])[:2]
                e = (m.group(1), name, sha, entry, keep_fn(fields), fields)
                entries.append(e)
                out.append(e)
                entry = []
            continue
        if in_list and ENTRY_START.match(line):
            entry = [line]
            continue
        out.append(line)
        if LIST_START.match(line):
            in_list = True
    base = {e[1] for e in entries if e[0] == "Sm107a" and e[4]}
    if arch == "107a":
        kept = base
    elif arch == "103a":
        twins = {}
        for e in entries:
            if e[0] == "Sm100f":
                twins.setdefault(twin_key(e[5]), []).append(e[1])
        kept, missing, keys = set(), [], set()
        for e in entries:
            if e[0] != "Sm107a" or not e[4]:
                continue
            keys.add(twin_key(e[5]))
            t = twins.get(twin_key(e[5]), [])
            if len(t) != 1:
                missing.append((e[1], t))
                continue
            assert name_stem(t[0]) == name_stem(e[1]), f"twin name mismatch: {e[1]} {t[0]}"
            kept.add(t[0])
        assert not missing, f"no unique Sm100f twin: {missing}"
        sm103 = [e for e in entries if e[0] == "Sm103a"]
        hits = [e[1] for e in sm103 if twin_key(e[5]) in keys]
        assert not hits, f"Sm103a builds of kept configs (use them instead of the Sm100f twins): {hits}"
        print(f"{kind}: {len(sm103)} Sm103a builds in the manifest, none of a kept config")
    else:
        raise SystemExit(f"unknown arch {arch}")
    sm = {"107a": "Sm107a", "103a": "Sm100f"}[arch]
    lines, names = [], []
    for e in out:
        if isinstance(e, str):
            lines.append(e)
        elif e[0] == sm and e[1] in kept:
            lines.extend(e[3])
            names.append((e[1][0].upper() + e[1][1:], e[2]))
    out = lines
    assert in_list and names, "manifest layout changed"
    for i, line in enumerate(out):
        m = LIST_LEN.match(line)
        if m:
            out[i] = f"{m.group(1)}{len(names)}{m.group(2)}"
            break
    else:
        raise SystemExit("no ListLen declaration")
    open(dst, "w").write("\n".join(out))
    with open(cubins, "a") as fh:
        for name, sha in names:
            fh.write(f"{kind} {name} {sha}\n")
    print(f"{kind}: kept {len(names)} kernels")


if __name__ == "__main__":
    main()
