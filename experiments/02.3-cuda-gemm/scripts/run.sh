#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Choose one physical GPU index}"
[[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || exit 2
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
out=${1:-../../runs/gemm-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$(dirname "$out")"
mkdir "$out"
nvcc --version > "$out/toolchain.txt"
nvcc -O3 -std=c++17 -arch=sm_90 -Xptxas=-v scripts/bench.cu -lcublas -o "$out/bench" 2>"$out/build.log" || { cat "$out/build.log"; exit 1; }
snapshot() {
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,memory.used,utilization.gpu,power.limit,driver_version --format=csv
  local ids
  ids=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
  if [[ -n $ids ]]; then echo "Other compute processes present" >&2; exit 1; fi
}
snapshot > "$out/before.csv"
"$out/bench" > "$out/raw.jsonl"
snapshot > "$out/after.csv"
python3 scripts/analyze.py "$out/raw.jsonl"
