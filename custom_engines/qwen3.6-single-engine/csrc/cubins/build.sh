#!/usr/bin/env bash
# Build everything crates/q36k embeds into OUT (default $Q36K_CUBIN_DIR):
#   OUT/<name>.cubin   device-only compile of one translation unit (no host code, no fatbin, no registration), for
#                      every line of units/*.txt (one file per area: "<cubin name> <source rel. to csrc/> [nvcc flags]")
#   OUT/manifest.tsv   kernel key -> mangled name + parameter sizes of every cubin (manifest.py)
#   OUT/ARCH           the target, one line sm_<Q36K_CUBIN_ARCH> (e.g. sm_103a; crates/q36k/build.rs reads it)
#   OUT/abi.tsv        sizeof / offsetof of the structs mirrored in Rust, printed by every abi_*.cu probe
#   OUT/blobs/**       foreign blobs (prebuilt cubins, metainfo JSON), written by every collect/*.sh <OUT/blobs>
# crates/q36k/build.rs embeds the cubins and blobs and reads both tables (Q36K_CUBIN_DIR=OUT, or it runs this script).
#
# The device flags are those the units were always compiled with (the former C++ library's Release build): -O3
# -DNDEBUG -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda -lineinfo, target sm_<Q36K_CUBIN_ARCH> (SASS
# only). A unit's extra flags (per-TU defines and include directories) follow the common ones; they are bash words, so
# quoting and ${VAR} work: CSRC (this csrc/), CUDA_HOME and the environment (e.g. CUTLASS_DIR).
# An abi_*.cu probe may carry extra nvcc flags on a line "// q36k-nvcc-flags: <flags>". Probes are host programs
# linked with unresolved symbols ignored (they include an area .cu but never call into it); no GPU needed.
#
# Environment: CUDA_HOME, Q36K_CUBIN_ARCH (107a: Rubin, the default; 103a: GB300; exported to the collect scripts),
# Q36K_SKIP_FOREIGN=1 (skip collect/*.sh: no foreign blobs; only for builds whose areas use none), and the variables
# of the collect scripts: Q36K_FMHA_CUBIN_DIR (fmha.sh);
# Q36K_FLASHINFER_CUBIN_DIR, Q36K_CUBIN_CACHE, Q36K_FLASHINFER_CUBIN_REPO (fimoe.sh); Q36K_CUTE=0 (no CuTe DSL
# kernels), Q36K_CUTE_DIRS, Q36K_CUTE_EXPORT_DIR (cute.sh: exports the visible GPU's CuTe DSL set, ~2 min the first
# time; without a GPU it needs Q36K_CUTE_DIRS). Run inside the dev container.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
CSRC="$(cd "$here/.." && pwd)"
out="${1:-${Q36K_CUBIN_DIR:?usage: build.sh OUT (or set Q36K_CUBIN_DIR)}}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CSRC CUDA_HOME
nvcc="$CUDA_HOME/bin/nvcc"
arch="${Q36K_CUBIN_ARCH:-107a}"
case $arch in
  107a | 103a) ;;
  *) echo "build.sh: Q36K_CUBIN_ARCH=$arch is not supported (107a or 103a)" >&2; exit 1 ;;
esac
export Q36K_CUBIN_ARCH=$arch
mkdir -p "$out"
out="$(cd "$out" && pwd)"

target="$(uname -m | sed 's/aarch64/sbsa/')-linux"
flags=(--expt-relaxed-constexpr --expt-extended-lambda -lineinfo -O3 -DNDEBUG -std=c++20
       -I"$CSRC/include" -isystem "$CUDA_HOME/targets/$target/include" -isystem "$CUDA_HOME/targets/$target/include/cccl")

# ---- units ----------------------------------------------------------------------------------------------------------
names=() srcs=() extras=()
for list in "$here"/units/*.txt; do
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%%#*}"
    [ -n "${line// /}" ] || continue
    read -r name src rest <<< "$line"
    [[ $name =~ ^[a-z][a-z0-9_]*$ ]] || { echo "$list: bad cubin name '$name'" >&2; exit 1; }
    for n in "${names[@]}"; do [ "$n" != "$name" ] || { echo "$list: cubin $name listed twice" >&2; exit 1; }; done
    [ -f "$CSRC/$src" ] || { echo "$list: no source csrc/$src" >&2; exit 1; }
    names+=("$name") srcs+=("$src") extras+=("$rest")
  done < "$list"
done

pids=()
for i in "${!names[@]}"; do
  eval "extra=(${extras[$i]})"
  # -frandom-seed: a unit without external-linkage symbols otherwise gets a per-invocation anonymous-namespace id
  # in its mangled names (unreproducible manifest.tsv and cubin bytes).
  "$nvcc" "${flags[@]}" "${extra[@]}" -frandom-seed="${names[$i]}" -cubin -gencode "arch=compute_$arch,code=sm_$arch" \
    -x cu "$CSRC/${srcs[$i]}" -o "$out/${names[$i]}.cubin.tmp" &
  pids+=($!)
done

# ---- ABI probes -----------------------------------------------------------------------------------------------------
probes=()
for p in "$here"/abi_*.cu; do
  [ -e "$p" ] || continue
  b=$(basename "$p" .cu)
  pf=$(sed -n 's|^// q36k-nvcc-flags:||p' "$p")
  eval "pextra=($pf)"
  "$nvcc" "${flags[@]}" "${pextra[@]}" -gencode "arch=compute_$arch,code=compute_$arch" -x cu "$p" \
    -Xlinker --unresolved-symbols=ignore-all,-z,lazy -o "$out/$b" &
  pids+=($!)
  probes+=("$b")
done
for p in "${pids[@]}"; do wait "$p"; done

rm -f "$out"/*.cubin
for name in "${names[@]}"; do mv "$out/$name.cubin.tmp" "$out/$name.cubin"; done
: > "$out/abi.tsv.tmp"
for b in "${probes[@]}"; do "$out/$b" >> "$out/abi.tsv.tmp"; rm -f "$out/$b"; done
mv "$out/abi.tsv.tmp" "$out/abi.tsv"
python3 "$here/manifest.py" --out "$out/manifest.tsv" $(for n in "${names[@]}"; do echo "$out/$n.cubin"; done)
echo "q36k cubins: $(wc -l < "$out/manifest.tsv") kernels in ${#names[@]} cubins, $(wc -l < "$out/abi.tsv") ABI lines -> $out"
echo "sm_$arch" > "$out/ARCH"

# ---- foreign blobs --------------------------------------------------------------------------------------------------
if [ "${Q36K_SKIP_FOREIGN:-0}" = 1 ]; then
  rm -rf "$out/blobs" && mkdir -p "$out/blobs"
  echo "q36k blobs: Q36K_SKIP_FOREIGN=1, collect/*.sh skipped"
else
  mkdir -p "$out/blobs"
  for c in "$here"/collect/*.sh; do
    [ -e "$c" ] || continue
    bash "$c" "$out/blobs"
  done
fi
echo "q36k blobs: $(find "$out/blobs" -type f | wc -l) files, $(du -sh "$out/blobs" | cut -f1)"
