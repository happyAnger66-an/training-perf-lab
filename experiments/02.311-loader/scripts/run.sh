#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
source ../02.5-ppu-gemm/scripts/env.sh
export CUDA_VISIBLE_DEVICES=7
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$1
seed=$2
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
python3 -c 'import torch; print(torch.__version__)' >> "$out/sdk.txt"
nvcc --version > "$out/compiler.txt"
flags=(-arch=sm_90 -O3 -std=c++17 -I../02.3-cuda-gemm/scripts -I../02.17-ppu-linear/scripts -I../02.18-ppu-dw/scripts)
nvcc "${flags[@]}" -shared -Xcompiler -fPIC ../02.309-ppu-train-relu-host-309/scripts/bench.cu -lcublasLt -lcublas -o "$out/trace.so"
snapshot > "$out/pre.csv"
grep -Eq '^7, ZW-M890P, [0-9]{1,2}, 0,' "$out/pre.csv"
timeout 200 python3 -B scripts/loader.py "$out" "$seed"
snapshot > "$out/after.csv"
(cd "$out" && sha256sum *.csv *.jsonl *.txt > SHA256SUMS)
