#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
source ../02.5-ppu-gemm/scripts/env.sh
export CUDA_VISIBLE_DEVICES=6,7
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
for id in 6 7; do grep -Eq "^$id, ZW-M890P, [0-9]{1,2}, 0," "$out/before.csv"; done
head -1 "$PPU_HOME/release.yaml" > "$out/sdk.txt"
python3 -c 'import torch; print(torch.__version__)' >> "$out/sdk.txt"
ppu-smi topo -m | grep -E '^ *PPU[67] ' | sed 's/[[:space:]]*$//' > "$out/links.txt"
snapshot > "$out/pre.csv"
for id in 6 7; do grep -Eq "^$id, ZW-M890P, [0-9]{1,2}, 0," "$out/pre.csv"; done
timeout 190 torchrun --standalone --nnodes=1 --nproc-per-node=2 scripts/overlap.py "$out" "$seed"
snapshot > "$out/after.csv"
(cd "$out" && sha256sum *.csv *.jsonl *.txt > SHA256SUMS)
