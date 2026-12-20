#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
source ../02.5-ppu-gemm/scripts/env.sh
export CUDA_VISIBLE_DEVICES=7
out=$1
mkdir "$out"
snapshot() {
    local ids
    ids=$(ppu-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$ids" ]] || { echo "Other compute processes present" >&2; exit 1; }
    ppu-smi --query-ppu=index,name,memory.used,utilization.ppu,power.limit --format=csv,noheader,nounits
}
snapshot > "$out/before.csv"
grep -Eq '^7, ZW-M890P, [0-9]+, 0,' "$out/before.csv"
head -1 "$PPU_HOME/release.yaml" > "$out/sdk.txt"
nvcc --version > "$out/compiler.txt"
nvcc -arch=sm_90 -O3 -std=c++17 -I../02.18-ppu-dw/scripts -I../02.3-cuda-gemm/scripts -I../02.17-ppu-linear/scripts scripts/bench.cu -lcublasLt -lcublas -o "$out/bench"
snapshot > "$out/pre-resource.csv"
grep -Eq '^7, ZW-M890P, [0-9]{1,2}, 0,' "$out/pre-resource.csv"
timeout 60 "$out/bench" 0 "$out/resources.csv"
cat "$out/resources.csv"
seeds=(42 43)
if [[ ${2:-} == repeat ]]; then seeds=(142 143); fi
for seed in "${seeds[@]}"; do
    snapshot > "$out/pre-$seed.csv"
    grep -Eq '^7, ZW-M890P, [0-9]{1,2}, 0,' "$out/pre-$seed.csv"
    timeout 240 "$out/bench" "$seed" "$out/run-$seed.jsonl"
    wc -l "$out/run-$seed.jsonl"
done
snapshot > "$out/after.csv"
(cd "$out" && sha256sum *.csv *.jsonl *.txt > SHA256SUMS)
