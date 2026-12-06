#!/bin/bash
# Fetch header-only third-party dependencies (CUTLASS at the pinned commit).
set -e
cd "$(dirname "$0")/.."
if [ ! -d third_party/cutlass/include ]; then
  git clone -q https://github.com/NVIDIA/cutlass.git third_party/cutlass
fi
git -C third_party/cutlass checkout -q 0b55a2f691d69981583568fd9eb69687b1f0de8a
echo "CUTLASS ready at $(git -C third_party/cutlass rev-parse --short HEAD)"
