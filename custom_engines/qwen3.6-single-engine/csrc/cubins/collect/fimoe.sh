#!/usr/bin/env bash
# Foreign blobs: the trtllm-gen dense GEMM and batched GEMM (MoE) cubins of csrc/third_party/flashinfer_moe (gemm and
# moe areas) and their metainfo.
#   collect/fimoe.sh <blobs dir>   (run by csrc/cubins/build.sh)
# Bundle arch Q36K_CUBIN_ARCH (default 107a): 107a reads cubins.txt and meta/{gemm,bmm}/flashinferMetaInfo.h, 103a
# cubins.sm103a.txt and meta/{gemm,bmm}/flashinferMetaInfo.sm103a.h (the Sm100f twins).
# Writes <blobs>/fimoe/{gemm,bmm}/<Name>.cubin for every line of the cubin list and <blobs>/fimoe/{gemm,bmm}/metainfo.json.
# Lookup: Q36K_FLASHINFER_CUBIN_DIR (default: the python3
# flashinfer_cubin package's cubins/), else the download cache Q36K_CUBIN_CACHE (default
# ${XDG_CACHE_HOME:-~/.cache}/q36k/cubins), filled from Q36K_FLASHINFER_CUBIN_REPO when missing; every cubin is checked
# against its cubins.txt sha256. The blob names are what loadCubinData() asks for (GemmOptions.h): the kernel's
# function name with an upper-case first letter.
set -euo pipefail
out=$1
here="$(cd "$(dirname "$0")/.." && pwd)"
fm="$here/../third_party/flashinfer_moe"
case ${Q36K_CUBIN_ARCH:-107a} in 107a) sfx= ;; 103a) sfx=.sm103a ;; *) echo "fimoe: unsupported Q36K_CUBIN_ARCH=$Q36K_CUBIN_ARCH" >&2; exit 1 ;; esac
# Artifact pins (= tools/vendor.sh) and the repo default below: docker/fetch-cubins.sh parses these three lines.
gemm_pin=7b1fc253cd6237950e76310873f4acf4d97a3904/gemm-b738138-25754e6
bmm_pin=8ee504560a86b6c72b8c941d3003e8fb1804b1b6/batched_gemm-fdba669-16ba8ed
dir="${Q36K_FLASHINFER_CUBIN_DIR:-}"
if [ -z "$dir" ]; then
  dir=$(python3 -c "import flashinfer_cubin, os; print(os.path.join(os.path.dirname(flashinfer_cubin.__file__), 'cubins'))" 2>/dev/null) || dir=""
  [ -d "$dir" ] || dir=""
fi
cache="${Q36K_CUBIN_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/q36k/cubins}"
repo="${Q36K_FLASHINFER_CUBIN_REPO:-https://edge.urm.nvidia.com/artifactory/sw-kernelinferencelibrary-public-generic-local}"
sha() { sha256sum < "$1" | cut -d' ' -f1; }
mkdir -p "$out/fimoe/gemm" "$out/fimoe/bmm"
n=0 dl=0
while read -r kind name want; do
  case $kind in gemm) pin=$gemm_pin ;; bmm) pin=$bmm_pin ;; *) echo "fimoe: bad kind $kind" >&2; exit 1 ;; esac
  rel=$pin/$name.cubin dst="$out/fimoe/$kind/$name.cubin"
  n=$((n + 1))
  [ -f "$dst" ] && [ "$(sha "$dst")" = "$want" ] && continue
  src="$dir/$rel"
  if [ -z "$dir" ] || [ ! -f "$src" ]; then
    src="$cache/$rel"
    if [ ! -f "$src" ]; then
      mkdir -p "$(dirname "$src")"
      curl -fsSL -o "$src.part" "$repo/$rel" || { rm -f "$src.part"; echo "fimoe: $rel not found and download failed" >&2; exit 1; }
      [ "$(sha "$src.part")" = "$want" ] || { rm -f "$src.part"; echo "fimoe: sha256 mismatch for downloaded $rel" >&2; exit 1; }
      mv "$src.part" "$src"
      dl=$((dl + 1))
    fi
  fi
  [ "$(sha "$src")" = "$want" ] || { echo "fimoe: sha256 mismatch for $src" >&2; exit 1; }
  cp "$src" "$dst.tmp" && mv "$dst.tmp" "$dst"
done < "$fm/cubins$sfx.txt"
inc="$fm/include/flashinfer/trtllm"
for kind in gemm bmm; do
  if [ $kind = gemm ]; then sh="$inc/gemm/trtllmGen_gemm_export/GemmOptions.h" st=GemmConfig
  else sh="$inc/batched_gemm/trtllmGen_bmm_export/BatchedGemmOptions.h" st=BatchedGemmConfig; fi
  python3 "$here/metainfo.py" --header "$fm/meta/$kind/flashinferMetaInfo$sfx.h" --struct-header "$sh" --struct $st \
    --blob-prefix "fimoe/$kind/" --blob-dir "$out" --source-name "csrc/third_party/flashinfer_moe/meta/$kind/flashinferMetaInfo$sfx.h" \
    > "$out/fimoe/$kind/metainfo.json.tmp"
  mv "$out/fimoe/$kind/metainfo.json.tmp" "$out/fimoe/$kind/metainfo.json"
done
echo "fimoe: $n cubins ($dl downloaded) + gemm/bmm metainfo.json (flashinfer_cubin: ${dir:-none}, cache: $cache)"
