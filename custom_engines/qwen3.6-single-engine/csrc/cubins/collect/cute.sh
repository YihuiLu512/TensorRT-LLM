#!/usr/bin/env bash
# Foreign blobs: the CuTe DSL AOT kernels (KF prefill attention, FlashInfer chunked GDN, SM107 MXFP8 and BF16 GEMM
# tactics) as cubins + launch manifests for crate::cute.
#   collect/cute.sh <blobs dir>   (run by csrc/cubins/build.sh)
# Sets (one per SM count, all of arch sm_$Q36K_CUBIN_ARCH; layout <...>/sm<N>/{attn_kf,gdn_fi,gemm_cute,gemm_bf16},
# the kernels of the arch, see cute/export_set.sh):
#   - Q36K_CUTE_DIRS: sets exported on other boards (';'- or ':'-separated); they must be
#     current (cute/export_set.sh --verify), else this fails;
#   - the visible GPU's set, exported (when missing or stale) into Q36K_CUTE_EXPORT_DIR (default <blobs>/../cute-sets)
#     by cute/export_set.sh, if a GPU of that arch is visible and Q36K_CUTE_DIRS has no set for its SM count.
# Each set is captured (cute/capture.py: the generated launchers' parameters at probe shapes, no GPU time) when its
# capture is missing or older than its exports; that needs a GPU of the set's arch, so sets from elsewhere must carry
# their capture.jsonl if this machine has none. cute/collect.py then writes <blobs>/cute/<form>.cubin, forms.json,
# sets.json. Q36K_CUTE=0 skips everything (crate::cute then reports the kernels unavailable). The parameter check of
# the Rust launchers against
# these captures is cute/check.sh (a GPU step, see there).
set -euo pipefail
out=$1
here="$(cd "$(dirname "$0")/.." && pwd)"
c="$here/cute"
if [ "${Q36K_CUTE:-1}" = 0 ]; then
  rm -rf "$out/cute"
  echo "cute: Q36K_CUTE=0, no CuTe DSL kernels"
  exit 0
fi
sets=()
IFS=';:' read -r -a dirs <<< "${Q36K_CUTE_DIRS:-}"
for d in "${dirs[@]}"; do
  [ -n "$d" ] || continue
  d="$(cd "$d" && pwd)"
  [[ $d =~ /sm[0-9]+$ ]] || { echo "cute: Q36K_CUTE_DIRS: $d is not a set directory <...>/sm<N>" >&2; exit 1; }
  bash "$c/export_set.sh" --verify "$d"
  sets+=("$d")
done
# A GPU counts only if it is of the bundle's arch (Q36K_CUBIN_ARCH, exported by build.sh).
gpu=0
read -r nsm cc < <(python3 -c "import torch; p = torch.cuda.get_device_properties(0)
print(p.multi_processor_count, f'{p.major}{p.minor}')" 2>/dev/null) || true
[[ ${nsm:-} =~ ^[0-9]+$ ]] && [ "${cc}a" = "${Q36K_CUBIN_ARCH:-107a}" ] && gpu=1
have=0
for d in "${sets[@]}"; do [[ $d != */sm$nsm ]] || have=1; done
if [ "$gpu" = 1 ] && [ "$have" = 0 ]; then  # the GPU's own set, unless Q36K_CUTE_DIRS has one for its SM count
  root="${Q36K_CUTE_EXPORT_DIR:-$out/../cute-sets}"
  mkdir -p "$root"
  local_set=$(bash "$c/export_set.sh" "$root" | tail -n1)
  sets+=("$(cd "$local_set" && pwd)")
fi
[ "${#sets[@]}" -gt 0 ] || {
  echo "cute: CuTe DSL exports need a GPU: build on one, set Q36K_CUTE_DIRS=<sets>, or Q36K_CUTE=0" >&2
  exit 1
}
for d in "${sets[@]}"; do
  cap="$d/capture.jsonl"
  if [ ! -f "$cap" ] || [ -n "$(find "$d"/{attn_kf,gdn_fi,gemm_cute,gemm_bf16} -newer "$cap" -print -quit 2>/dev/null)" ]; then
    [ "$gpu" = 1 ] || { echo "cute: $d has no current capture.jsonl and no GPU is visible to make one" >&2; exit 1; }
    python3 "$c/capture.py" "$d"
  fi
done
python3 "$c/collect.py" --blobs "$out" "${sets[@]}"
