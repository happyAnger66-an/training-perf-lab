#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
source scripts/env.sh
out=$1
mkdir "$out"
python ../02.4-ppu-m890p/scripts/inventory.py > "$out/before.json"
export CUDA_VISIBLE_DEVICES=7
python scripts/collect.py "$out"
unset CUDA_VISIBLE_DEVICES
python ../02.4-ppu-m890p/scripts/inventory.py > "$out/after.json"
export CUDA_VISIBLE_DEVICES=7
python ../02.2-ncu/scripts/activity.py "$out"
snapshot() {
    local ids
    ids=$(ppu-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z $ids ]] || { echo "Occupied"; exit 1; }
    ppu-smi --query-ppu=index,name,memory.used,utilization.ppu,power.limit --format=csv,noheader,nounits
}
for i in 1 2; do
    run="$out/native$i"
    mkdir "$run"
    nvcc --version > "$run/toolchain.txt"
    nvcc -arch=sm_90 -O3 -std=c++17 ../02.3-cuda-gemm/scripts/bench.cu -lcublas -o "$run/bench" > "$run/build.log" 2>&1
    snapshot > "$run/before.csv"
    timeout 300 "$run/bench" > "$run/stdout.log" 2>"$run/stderr.log" || { tail -5 "$run/stderr.log" |cut -c1-140; exit 1; }
    grep '^{"kind":' "$run/stdout.log" > "$run/raw.jsonl"
    snapshot > "$run/after.csv"
    wc -l "$run/raw.jsonl"
done
(cd "$out" && sha256sum *.json *.jsonl native*/{before.csv,after.csv,raw.jsonl,toolchain.txt} > SHA256SUMS)
