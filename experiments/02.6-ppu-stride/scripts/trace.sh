#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
source ../02.5-ppu-gemm/scripts/env.sh
export CUDA_VISIBLE_DEVICES=7
out=$1
mkdir "$out"
src=../02.3-cuda-gemm/scripts
python3 scripts/variants.py "$src/kernels.cuh" > "$out/padded.cuh"
nvcc -arch=sm_90 -O3 -std=c++17 -shared -Xcompiler -fPIC -I"$src" -I"$out" scripts/trace.cu -o "$out/trace.so"
ids=$(ppu-smi --query-compute-apps=pid --format=csv,noheader)
[[ -z $ids ]]
python3 scripts/trace.py "$out"
(cd "$out" && sha256sum events.jsonl > SHA256SUMS)
