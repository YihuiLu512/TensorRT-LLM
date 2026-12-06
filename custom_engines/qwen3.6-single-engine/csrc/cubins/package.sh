#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Package the kernel bundle the release builds from (Q36K_CUBIN_DIR of crates/q36k):
#   package.sh OUT [--from DIR]
# Builds the bundle with build.sh into OUT/stage (or takes the finished build.sh output DIR, or an unpacked bundle to
# repackage: its VERSION's cuda line is kept), checks it and writes
#   OUT/q36k-cubins-<version>.tar.gz          one top-level directory q36k-cubins-<version>/ (unpack it, point
#                                             Q36K_CUBIN_DIR at it)
#   OUT/q36k-cubins-<version>.tar.gz.sha256   sha256sum line of the tarball
# <version> = <workspace version>-sm_<arch>-<first 12 hex of the sha256 of SHA256SUMS>: the name changes whenever
# any packaged byte changes.
#
# Contents (exactly what crates/q36k/build.rs reads, plus provenance):
#   <cubin>.cubin      device-only cubins of the q36k kernels (one per translation unit of units/*.txt)
#   manifest.tsv       kernel key -> mangled name + parameter sizes;   abi.tsv: C++ struct layouts for the Rust mirrors
#   blobs/fmha/        trtllm-gen FMHA cubins + metainfo.json (FlashInfer)
#   blobs/fimoe/       trtllm-gen dense GEMM / batched GEMM cubins + metainfo.json (FlashInfer)
#   blobs/cute/        CuTe DSL kernel cubins, forms.json, sets.json (one set per SM count, each of the bundle's arch)
#   ARCH               the target arch, one line sm_<arch> (crates/q36k/build.rs)
#   LICENSE, NOTICE    the repository's (NOTICE without its <internal> spans: tools/release.py strip-internal)
#   THIRD_PARTY_NOTICES.txt  the repository's: license texts of the third-party code in the kernels
#   VERSION            version, target arch, CUDA toolkit, CuTe DSL SM counts, kernel / blob counts
#   SHA256SUMS         sha256 of every other file
# Build intermediates (cute-sets/, *.tmp) are not packaged. The contents are device code (CUDA ELF) and text only,
# so one bundle serves every host architecture; the script fails on any other file type.
#
# Environment: everything build.sh reads. Q36K_CUTE_DIRS lists the CuTe DSL sets available to the build (sets exported
# on boards with other SM counts; the visible GPU's set is exported and added by build.sh). Q36K_CUBIN_ARCH (107a:
# Rubin, default; 103a: GB300) is the bundle's arch. Q36K_BUNDLE_SMS="<n> ..." selects the sets packaged (default for
# 107a: 212, the release target; 103a has no default, the GB300 SM count is board-specific): the others are dropped
# from sets.json, and packaging fails if a requested one is missing. Internal bundles name every count they need.
# Q36K_SKIP_FOREIGN=1 and Q36K_CUTE=0 are refused: a release bundle carries every kernel.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
out="" from=""
while [ $# -gt 0 ]; do
  case $1 in
    --from) from=${2:?--from DIR}; shift 2 ;;
    -h | --help) sed -n '5,34p' "$0"; exit 0 ;;
    *) [ -z "$out" ] || { echo "package: one OUT only" >&2; exit 2; }; out=$1; shift ;;
  esac
done
[ -n "$out" ] || { echo "usage: package.sh OUT [--from DIR]" >&2; exit 2; }
[ "${Q36K_SKIP_FOREIGN:-0}" != 1 ] && [ "${Q36K_CUTE:-1}" != 0 ] ||
  { echo "package: Q36K_SKIP_FOREIGN=1 / Q36K_CUTE=0 build incomplete bundles; unset them" >&2; exit 1; }
arch="${Q36K_CUBIN_ARCH:-107a}"
case $arch in
  107a) bundle_sms=${Q36K_BUNDLE_SMS:-212} ;;
  103a) bundle_sms=${Q36K_BUNDLE_SMS:?package: set Q36K_BUNDLE_SMS to the SM counts of the sm_103a bundle} ;;
  *) echo "package: Q36K_CUBIN_ARCH=$arch is not supported (107a or 103a)" >&2; exit 1 ;;
esac
mkdir -p "$out"
out="$(cd "$out" && pwd)"
if [ -z "$from" ]; then
  from="$out/stage"
  bash "$here/build.sh" "$from"
fi
from="$(cd "$from" && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
[ "$(cat "$from/ARCH" 2>/dev/null)" = "sm_$arch" ] ||
  { echo "package: $from/ARCH is not sm_$arch (Q36K_CUBIN_ARCH)" >&2; exit 1; }

# ---- checks ---------------------------------------------------------------------------------------------------------
for f in manifest.tsv abi.tsv blobs/fmha/metainfo.json blobs/fimoe/gemm/metainfo.json blobs/fimoe/bmm/metainfo.json \
         blobs/cute/forms.json blobs/cute/sets.json; do
  [ -s "$from/$f" ] || { echo "package: $from/$f is missing" >&2; exit 1; }
done
# Every kernel crates/q36k launches, with the parameter sizes it launches it with, and no other (build.rs repeats this
# check at build time; "-" in kernels/*.tsv = no parameters).
want=$(grep -hv '^#' "$root"/crates/q36k/kernels/*.tsv | grep -v '^[[:space:]]*$' | sed 's/\t-$/\t/' | sort)
have=$(cut -f1,2,4 "$from/manifest.tsv" | sort)
[ "$want" = "$have" ] || {
  echo "package: $from/manifest.tsv does not match crates/q36k/kernels/*.tsv:" >&2
  diff <(echo "$want") <(echo "$have") | head -20 >&2
  exit 1
}
cubins=$(cut -f1 "$from/manifest.tsv" | sort -u)
for c in $cubins; do [ -s "$from/$c.cubin" ] || { echo "package: $from/$c.cubin is missing" >&2; exit 1; }; done
have_sms=$(python3 - "$from/blobs/cute/sets.json" "sm_$arch" <<'EOF'
import json, sys
sets = json.load(open(sys.argv[1]))
bad = sorted(s["nsm"] for s in sets if s.get("arch") != sys.argv[2])
if bad:
    sys.exit(f"package: CuTe DSL sets for SM counts {bad} are not {sys.argv[2]} sets")
print(" ".join(str(n) for n in sorted(s["nsm"] for s in sets)))
EOF
)
sms=$(tr ' ' '\n' <<< "$bundle_sms" | grep . | sort -n | paste -sd' ')
for n in $sms; do
  grep -qw "$n" <<< "$have_sms" ||
    { echo "package: no CuTe DSL set for SM count $n (built sets: '$have_sms'); add it with Q36K_CUTE_DIRS" >&2; exit 1; }
done

# ---- stage ----------------------------------------------------------------------------------------------------------
tmp="$out/.pkg.$$"
rm -rf "$tmp"
trap 'rm -rf "$tmp"' EXIT
d="$tmp/b"
mkdir -p "$d"
for c in $cubins; do cp "$from/$c.cubin" "$d/"; done
cp "$from/manifest.tsv" "$from/abi.tsv" "$from/ARCH" "$d/"
cp -r "$from/blobs" "$d/blobs"
find "$d/blobs" -name '*.tmp' -delete
# Only the selected SM counts' CuTe DSL constants (the cubins are the same for every set).
python3 - "$d/blobs/cute/sets.json" $sms <<'EOF'
import json, sys
path, want = sys.argv[1], {int(n) for n in sys.argv[2:]}
sets = [s for s in json.load(open(path)) if s["nsm"] in want]
assert {s["nsm"] for s in sets} == want, (sorted(s["nsm"] for s in sets), sorted(want))
json.dump(sets, open(path, "w"), indent=1, sort_keys=True)
EOF
cp "$root/LICENSE" "$root/THIRD_PARTY_NOTICES.txt" "$d/"
python3 "$root/tools/release.py" strip-internal "$root/NOTICE" > "$d/NOTICE"

# Host independence: CUDA ELF (e_machine 190) or text (JSON, TSV, the license files) only.
python3 - "$d" <<'EOF'
import os, struct, sys
root = sys.argv[1]
kinds = {}
for dp, _, fs in os.walk(root):
    for f in fs:
        p = os.path.join(dp, f)
        b = open(p, "rb").read()
        if b[:4] == b"\x7fELF":
            if b[4] != 2 or struct.unpack_from("<H", b, 18)[0] != 190:
                sys.exit(f"package: {p} is an ELF file but not a 64-bit CUDA cubin")
            k = "cuda-elf"
        else:
            try:
                b.decode("utf-8")
            except UnicodeDecodeError:
                sys.exit(f"package: {p} is neither a CUDA ELF nor UTF-8 text")
            k = "text"
        kinds[k] = kinds.get(k, 0) + 1
print("package: host-independent contents:", ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())))
EOF

nk=$(wc -l < "$d/manifest.tsv")
nb=$(find "$d/blobs" -type f | wc -l)
if [ -f "$from/VERSION" ]; then
  cuda_ver=$(sed -n 's/^cuda //p' "$from/VERSION")
else
  cuda_ver=$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')
fi
wver=$(sed -n '/^\[workspace.package\]/,/^\[/s/^version *= *"\(.*\)"/\1/p' "$root/Cargo.toml")
(cd "$d" && find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS)
ver="$wver-sm_$arch-$(sha256sum < "$d/SHA256SUMS" | cut -c1-12)"
cat > "$d/VERSION" <<EOF
q36k-cubins $ver
arch sm_$arch
cuda $cuda_ver
cute_sms $sms
kernels $nk in $(wc -w <<< "$cubins") cubins
blobs $nb
EOF
(cd "$d" && sha256sum VERSION >> SHA256SUMS)
name="q36k-cubins-$ver"
mv "$d" "$tmp/$name"
# Reproducible archive: sorted names, fixed owner and mtime, gzip without a timestamp.
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 -C "$tmp" -cf - "$name" | gzip -n -9 > "$out/$name.tar.gz"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
echo "package: $out/$name.tar.gz ($(du -h "$out/$name.tar.gz" | cut -f1); $nk kernels, $nb blobs, CuTe DSL sets for SM counts $sms)"
cat "$out/$name.tar.gz.sha256"
