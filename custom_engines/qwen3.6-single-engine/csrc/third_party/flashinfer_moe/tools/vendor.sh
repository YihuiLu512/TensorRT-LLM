#!/usr/bin/env bash
# Re-vendor the FlashInfer trtllm-gen GEMM / fused-MoE runner sources used by q36k gemm+moe areas.
#   tools/vendor.sh <site-packages with flashinfer/ + flashinfer_cubin/ of FlashInfer 0.7.4>
# One source (csrc/third_party/README.md, "gemm / moe"), the flashinfer-python + flashinfer-cubin 0.7.4 wheels:
# runner/routing sources and headers, the dense-GEMM cubin pack (TRTLLM_GEN_GEMM 7b1fc253) and the MoE batched-GEMM
# cubin pack (TRTLLM_GEN_BMM 8ee50456) with their export headers and manifests.
# Copies the sources/headers listed below (the device code of the routing / finalize units of
# csrc/cubins/units/moe.txt and the headers the gemm / moe units include), filters the kernel
# manifests and regenerates the cubin lists (cubins.txt, cubins.sm103a.txt). Cubins themselves are not vendored: the bundle build
# collects them (csrc/cubins/collect/fimoe.sh; its gemm_pin / bmm_pin must equal the pins below).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
sp="$1"
fi="$sp/flashinfer/data"
bmm="$sp/flashinfer_cubin/cubins/8ee504560a86b6c72b8c941d3003e8fb1804b1b6/batched_gemm-fdba669-16ba8ed"
gemm="$sp/flashinfer_cubin/cubins/7b1fc253cd6237950e76310873f4acf4d97a3904/gemm-b738138-25754e6"
for d in "$fi/csrc" "$bmm/include" "$gemm/include"; do
  [[ -d "$d" ]] || { echo "vendor.sh: missing $d" >&2; exit 1; }
done

rm -rf "$here/include/flashinfer" "$here/include/tensorrt_llm" "$here/src" "$here/meta"
mkdir -p "$here/include/flashinfer/trtllm/common" "$here/include/flashinfer/trtllm/batched_gemm" \
  "$here/include/flashinfer/trtllm/fused_moe" "$here/include/flashinfer/trtllm/gemm" \
  "$here/include/tensorrt_llm/common" "$here/src" "$here/meta/gemm" "$here/meta/bmm"

inc="$fi/include/flashinfer"
cp "$inc/exception.h" "$inc/utils.cuh" "$here/include/flashinfer/"
cp "$inc/trtllm/common/cudaUtils.h" "$here/include/flashinfer/trtllm/common/"
for f in DevKernel.h IntFastDiv.h RoutingCustomPolicy.cuh RoutingDevKernel.h RoutingKernel.cuh \
         RoutingKernel.h RoutingKernelTopK.cuh; do
  cp "$inc/trtllm/fused_moe/$f" "$here/include/flashinfer/trtllm/fused_moe/"
done
cp -r "$bmm/include/trtllmGen_bmm_export" "$here/include/flashinfer/trtllm/batched_gemm/"
cp -r "$gemm/include/trtllmGen_gemm_export" "$here/include/flashinfer/trtllm/gemm/"
find "$here/include/flashinfer/trtllm" -name '*.lock' -delete
# The runner interfaces are ported to crates/q36k (trtllm::gemm, trtllm::bmm); nothing compiled includes them.
rm "$here/include/flashinfer/trtllm/gemm/trtllmGen_gemm_export/GemmInterface.h" \
  "$here/include/flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/BatchedGemmInterface.h"

nv="$fi/csrc/nv_internal"
for f in assert.h logger.h stringUtils.h tllmException.h; do
  cp "$nv/include/tensorrt_llm/common/$f" "$here/include/tensorrt_llm/common/"
done

cs="$fi/csrc"
for f in routing_custom_entry routing_custom_block routing_custom_cluster routing_custom_cluster_large \
         routing_common dev_kernel; do
  cp "$cs/fused_moe/trtllm_backend/trtllm_fused_moe_$f.cu" "$here/src/"
done
cp "$cs/fused_moe/trtllm_backend/trtllm_fused_moe_routing_custom.cuh" "$here/src/"

# Per bundle arch: 107a -> cubins.txt, meta/*/flashinferMetaInfo.h; 103a -> the .sm103a variants.
for arch in 107a 103a; do
  [ $arch = 107a ] && sfx= || sfx=.sm$arch
  rm -f "$here/cubins$sfx.txt"
  python3 "$here/tools/filter_metainfo.py" gemm "$gemm/include/flashinferMetaInfo.h" \
    "$here/meta/gemm/flashinferMetaInfo$sfx.h" "$here/cubins$sfx.txt" $arch
  python3 "$here/tools/filter_metainfo.py" bmm "$bmm/include/flashinferMetaInfo.h" \
    "$here/meta/bmm/flashinferMetaInfo$sfx.h" "$here/cubins$sfx.txt" $arch
done
