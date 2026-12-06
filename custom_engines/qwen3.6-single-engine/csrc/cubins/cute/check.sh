#!/usr/bin/env bash
# Safety net of the CuTe DSL port: the Rust launchers (crate::cute) must rebuild the kernel parameter buffers the
# exporters' generated launchers compute (CUtensorMap descriptors: the same cuTensorMapEncodeTiled arguments, decoded
# from the generated descriptor; every other parameter byte for byte, bytes those leave uninitialized excepted), with
# the same grid, block, dynamic smem, launch attributes and load-time function attributes, for every form of every set
# at the capture shapes of capture.py; and every form must load. Also checks the descriptor decoder against the
# running driver and that injected argument changes fail. Run it on a GPU node of the sets' arch (dev container) after
# exporting or changing anything CuTe DSL (kernel sources, exporters, the CuTe DSL version, crates/q36k/src/cute):
#   csrc/cubins/cute/check.sh <cubin dir> [<set dir> ...]
# <cubin dir>: a csrc/cubins/build.sh output directory; it is (re)built with these sets (Q36K_CUTE_DIRS) so that the
# embedded manifests are the checked ones. Default sets: the visible GPU's, exported into <cubin dir>/../cute-sets.
# Exits non-zero on any mismatch. Environment: CARGO_TARGET_DIR (default <cubin dir>/../cargo), CARGO (cargo).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
out=${1:?usage: check.sh <cubin dir> [<set dir> ...]}
shift
mkdir -p "$out"
out="$(cd "$out" && pwd)"
sets=()
if [ $# -eq 0 ]; then
  sets+=("$(bash "$here/export_set.sh" "$out/../cute-sets" | tail -n1)")
else
  for d in "$@"; do sets+=("$(cd "$d" && pwd)"); done
fi
for d in "${sets[@]}"; do
  bash "$here/export_set.sh" --verify "$d"
  python3 "$here/capture.py" "$d"  # always fresh: the captures are the reference
done
dirs=$(IFS=';'; echo "${sets[*]}")
Q36K_CUTE_DIRS="$dirs" Q36K_CUTE_EXPORT_DIR="$out/../cute-sets" bash "$repo/csrc/cubins/build.sh" "$out"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$out/../cargo}"
check=$(IFS=':'; echo "${sets[*]}")
cd "$repo"
Q36K_CUBIN_DIR="$out" Q36K_CUTE_CHECK="$check" "${CARGO:-cargo}" test --release -p q36k --lib cute:: -- --nocapture \
  --test-threads 1
