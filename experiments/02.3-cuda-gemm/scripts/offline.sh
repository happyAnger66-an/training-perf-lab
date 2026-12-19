#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-../../runs/02.3}
mkdir -p "$out"
tools=${CUDA_TOOLS:-$(dirname "$(command -v ptxas)")}
g++ -std=c++17 -O2 -fopenmp scripts/check_indices.cpp -o "$out/check"
OMP_WAIT_POLICY=PASSIVE OMP_STACKSIZE=1M "$out/check" | tee "$out/index-check.txt"
nvcc -std=c++17 -O3 -arch=sm_80 scripts/bench.cu -lcublas -o "$out/bench-sm80"
nvcc -std=c++17 -O3 -arch=compute_80 -ptx scripts/device.cu -o "$out/device.ptx"
"$tools/ptxas" -arch=sm_90 -v "$out/device.ptx" -o "$out/device.cubin" 2>"$out/compiler.log"
"$tools/cuobjdump" --dump-sass "$out/device.cubin" > "$out/sass.txt"
{
    nvcc --version | tail -2
    "$tools/ptxas" --version | tail -2
    grep -v 'Compile time' "$out/compiler.log"
    awk '/Function :/{name=$3} /HMMA[.]/{if(!seen[name]++) print name, $2}' "$out/sass.txt"
} > "$out/resources.txt"
grep -q '^tensor16 HMMA' "$out/resources.txt"
cat "$out/resources.txt"
