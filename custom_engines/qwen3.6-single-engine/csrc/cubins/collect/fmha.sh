#!/usr/bin/env bash
# Foreign blobs: the trtllm-gen FMHA cubins of csrc/third_party/flashinfer_fmha (attn area) and their metainfo.
#   collect/fmha.sh <blobs dir>   (run by csrc/cubins/build.sh)
# Bundle arch Q36K_CUBIN_ARCH (default 107a): 107a reads cubins.sha256, flashInferMetaInfo.h, fmha_cubins.cpp; 103a their
# .sm103a variants (cubins.sm103a.sha256, flashInferMetaInfo.sm103a.h, fmha_cubins.sm103a.cpp).
# Writes <blobs>/fmha/<name>.cubin for every line of the sha256 list and <blobs>/fmha/metainfo.json
# (flashInferMetaInfo.h, see metainfo.py). Lookup: Q36K_FMHA_CUBIN_DIR (a pack's fmha/trtllm-gen directory), else
# <flashinfer_cubin cubins>/<fmha_pin>/fmha/trtllm-gen (Q36K_FLASHINFER_CUBIN_DIR, default: the python3
# flashinfer_cubin package's cubins/), else the download cache Q36K_CUBIN_CACHE (default
# ${XDG_CACHE_HOME:-~/.cache}/q36k/cubins; layout <fmha_pin>/fmha/trtllm-gen/<name>.cubin), filled from
# Q36K_FLASHINFER_CUBIN_REPO when missing; every cubin is checked against its sha256.
set -euo pipefail
out=$1
here="$(cd "$(dirname "$0")/.." && pwd)"
fi="$here/../third_party/flashinfer_fmha"
case ${Q36K_CUBIN_ARCH:-107a} in 107a) sfx= ;; 103a) sfx=.sm103a ;; *) echo "fmha: unsupported Q36K_CUBIN_ARCH=$Q36K_CUBIN_ARCH" >&2; exit 1 ;; esac
# Artifact pin (the TRTLLM_GEN_FMHA pack tools/extract_subset.py read) and the repo default below: docker/fetch-cubins.sh
# parses these two lines.
fmha_pin=f50085594b9adcf9cbde7b8ea108c8587fa99b4c
repo="${Q36K_FLASHINFER_CUBIN_REPO:-https://edge.urm.nvidia.com/artifactory/sw-kernelinferencelibrary-public-generic-local}"
dir="${Q36K_FMHA_CUBIN_DIR:-}"
if [ -z "$dir" ]; then
  cub="${Q36K_FLASHINFER_CUBIN_DIR:-}"
  [ -n "$cub" ] || cub=$(python3 -c "import flashinfer_cubin, os; print(os.path.join(os.path.dirname(flashinfer_cubin.__file__), 'cubins'))" 2>/dev/null) || cub=""
  dir="$cub/$fmha_pin/fmha/trtllm-gen"
  [ -n "$cub" ] && [ -d "$dir" ] || dir=""
fi
cache="${Q36K_CUBIN_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/q36k/cubins}"
sha() { sha256sum < "$1" | cut -d' ' -f1; }
mkdir -p "$out/fmha"
n=0 dl=0
while read -r want name; do
  rel=$fmha_pin/fmha/trtllm-gen/$name dst="$out/fmha/$name"
  n=$((n + 1))
  [ -f "$dst" ] && [ "$(sha "$dst")" = "$want" ] && continue
  src="$dir/$name"
  if [ -z "$dir" ] || [ ! -f "$src" ]; then
    src="$cache/$rel"
    if [ ! -f "$src" ]; then
      mkdir -p "$(dirname "$src")"
      curl -fsSL -o "$src.part" "$repo/$rel" || { rm -f "$src.part"; echo "fmha: $rel not found and download failed" >&2; exit 1; }
      [ "$(sha "$src.part")" = "$want" ] || { rm -f "$src.part"; echo "fmha: sha256 mismatch for downloaded $rel" >&2; exit 1; }
      mv "$src.part" "$src"
      dl=$((dl + 1))
    fi
  fi
  [ "$(sha "$src")" = "$want" ] || { echo "fmha: sha256 mismatch for $src" >&2; exit 1; }
  cp "$src" "$dst.tmp" && mv "$dst.tmp" "$dst"
done < "$fi/cubins$sfx.sha256"
inc="$fi/include/flashinfer/trtllm"
python3 "$here/metainfo.py" --header "$inc/fmha/flashInferMetaInfo$sfx.h" --struct-header "$inc/fmha/flashInferMetaInfo.h" \
  --struct TllmGenFmhaKernelMetaInfo --blob-prefix fmha/ --blob-dir "$out" --cubin-asm "$fi/src/fmha_cubins$sfx.cpp" \
  --symbols-from "$inc/common.h" --source-name "csrc/third_party/flashinfer_fmha/include/flashinfer/trtllm/fmha/flashInferMetaInfo$sfx.h" \
  > "$out/fmha/metainfo.json.tmp"
mv "$out/fmha/metainfo.json.tmp" "$out/fmha/metainfo.json"
echo "fmha: $n cubins ($dl downloaded) + metainfo.json (pack dir: ${dir:-none}, cache: $cache)"
