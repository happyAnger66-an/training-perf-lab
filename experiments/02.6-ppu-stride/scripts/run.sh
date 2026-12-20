#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
source ../02.5-ppu-gemm/scripts/env.sh
export CUDA_VISIBLE_DEVICES=7
out=$1
flags=()
case ${2:-stride} in
    stride) ;;
    reuse) flags=(-DTEST_REUSE) ;;
    *) exit 2 ;;
esac
mkdir "$out"
src=../02.3-cuda-gemm/scripts
snapshot() {
    local ids
    ids=$(ppu-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$ids" ]] || { echo "Other compute processes present" >&2; exit 1; }
    ppu-smi --query-ppu=index,name,memory.used,utilization.ppu,power.limit --format=csv,noheader,nounits
}
snapshot > "$out/before.csv"
python3 scripts/variants.py "$src/kernels.cuh" > "$out/padded.cuh"
nvcc --version > "$out/compiler.txt"
nvcc "${flags[@]}" -arch=sm_90 -O3 -std=c++17 -I"$src" -I"$out" scripts/bench.cu -o "$out/bench"
for seed in 42 43; do
    snapshot > "$out/pre-$seed.csv"
    timeout 240 "$out/bench" "$seed" "$out/run-$seed.jsonl"
    wc -l "$out/run-$seed.jsonl"
done
snapshot > "$out/after.csv"
(cd "$out" && sha256sum *.csv *.jsonl padded.cuh compiler.txt > SHA256SUMS)
