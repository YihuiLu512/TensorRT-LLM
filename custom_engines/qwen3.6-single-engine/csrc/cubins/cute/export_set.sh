#!/usr/bin/env bash
# The CuTe DSL kernel sets, exported with the exporters python/cutedsl/*/export.py (their arguments, the directory
# layout and the sm_107a stamps are those of the former CMake build, so sets exported by it stay current):
#   export_set.sh <root>            export the visible GPU's set into <root>/sm<N>/ (each kernel only when its stamp -
#                                   hashes of the kernel sources and the exporter, exporter arguments, the arch unless
#                                   sm_107a - differs); prints the set directory on the last line.
#   export_set.sh --verify <set>    fail unless every kernel of set directory <set> is current (exported from these
#                                   sources for the set's arch), as required of Q36K_CUTE_DIRS (collect/cute.sh).
# A set's arch is in <set>/ARCH (one line sm_<arch>; a set without it is sm_107a, as the former CMake build's). The
# kernels per arch: sm_107a {attn_kf,gdn_fi,gemm_cute,gemm_bf16}; sm_103a {attn_kf,gdn_fi,gemm_bf16} (the MXFP8 GEMM
# uses Rubin's K=64 FP8 MMA; KF attention is exported for sm_103a by export_sm103.py, which adapts kernel.py to the
# K=32 MMA and 512 TMEM columns, and whose hash is in the sm_103a attn_kf stamp only).
# Needs a GPU of arch Q36K_CUBIN_ARCH (default 107a) and the CuTe DSL (dev image) to export. Environment:
# Q36K_CUBIN_ARCH, Q36K_ATTN_KF_MAXP (default 2057), Q36K_GDN_FI_KERNEL.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
py="$(cd "$here/../../../python/cutedsl" && pwd)"
h() { sha256sum "$1" | cut -d' ' -f1; }
kf="$py/attn/kf_prefill" g="$py/gdn" mx="$py/gemm/sm107_mxfp8" bf="$py/gemm/sm107_bf16"
maxp="${Q36K_ATTN_KF_MAXP:-2057}"
names=(attn_kf gdn_fi gemm_cute gemm_bf16)
incs=(kf_dispatch.inc gdn_fi.inc mx107_dispatch.inc bf16_tactics.json)
mxst=""
for f in dense_blockscaled_gemm_sm107.py dense_blockscaled_gemm_sm100.py dense_blockscaled_gemm_sm100_common.py \
         epilogue_utils.py export.py; do
  mxst+="$(h "$mx/$f") "
done
base=("$(h "$kf/kernel.py") $(h "$kf/export.py") $maxp"
      "$(h "$g/fi_chunked/gdn_chunked_vs.py") $(h "$g/fi_chunked/gdn_sched_vs.py") $(h "$g/export.py") $(h "$g/fi_chunked/gdn_chunked_vs_sm107.py") ${Q36K_GDN_FI_KERNEL:-}"
      "$mxst"
      "$(h "$bf/dense_gemm_persistent.py") $(h "$bf/export.py")")
setarch() {  # setarch <arch>: kernels (indices into names), stamps and the KF exporter of a set of that arch
  case $1 in
    sm_107a) kernels=(0 1 2 3) stamps=("${base[@]}") kfx="$kf/export.py" ;;
    sm_103a)
      kernels=(0 1 3) stamps=() kfx="$kf/export_sm103.py"
      for s in "${base[@]}"; do stamps+=("$s $1"); done
      stamps[0]="${base[0]} $(h "$kfx") $1" ;;
    *) echo "cute: unsupported arch $1 (sm_107a or sm_103a)" >&2; exit 1 ;;
  esac
}
current() {  # current <kernel dir> <i>
  [ -f "$1/stamp" ] && [ "$(cat "$1/stamp")" = "${stamps[$2]}" ] && [ -f "$1/${incs[$2]}" ]
}

if [ "${1:-}" = --verify ]; then
  set_dir=${2:?usage: export_set.sh --verify <set dir>}
  arch=sm_107a
  [ ! -f "$set_dir/ARCH" ] || arch=$(cat "$set_dir/ARCH")
  setarch "$arch"
  for i in "${kernels[@]}"; do
    current "$set_dir/${names[$i]}" "$i" ||
      { echo "cute: $set_dir/${names[$i]} is missing or was exported from other sources: re-export it on a board with that SM count" >&2; exit 1; }
  done
  exit 0
fi

root=${1:?usage: export_set.sh <root> | --verify <set dir>}
arch="sm_${Q36K_CUBIN_ARCH:-107a}"
setarch "$arch"
read -r nsm cc < <(python3 -c "import torch; p = torch.cuda.get_device_properties(0); print(p.multi_processor_count, f'{p.major}{p.minor}')")
[[ $nsm =~ ^[0-9]+$ ]] || { echo "export_set: no GPU visible" >&2; exit 1; }
[ "sm_${cc}a" = "$arch" ] || { echo "export_set: the GPU is sm_${cc}a, Q36K_CUBIN_ARCH is ${arch#sm_}" >&2; exit 1; }
set_dir="$root/sm$nsm"
mkdir -p "$set_dir"
# A set of another arch with this SM count: its kernels' stamps differ, so all are re-exported; drop the others.
for i in 0 1 2 3; do [[ " ${kernels[*]} " = *" $i "* ]] || rm -rf "${set_dir:?}/${names[$i]}"; done
echo "$arch" > "$set_dir/ARCH"
args=("$kfx --maxp $maxp" "$g/export.py" "$mx/export.py" "$bf/export.py")
for i in "${kernels[@]}"; do
  out="$set_dir/${names[$i]}"
  if current "$out" "$i"; then
    echo "cute: ${names[$i]} sm$nsm current" >&2
    continue
  fi
  echo "cute: exporting ${names[$i]} into $out" >&2
  rm -rf "$out"
  python3 ${args[$i]} --out-dir "$out" >&2
  printf '%s' "${stamps[$i]}" > "$out/stamp"
done
echo "$set_dir"
