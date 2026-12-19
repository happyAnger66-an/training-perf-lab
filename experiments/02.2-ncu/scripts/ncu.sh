#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Select one idle GPU}"
ncu=${NCU:-/usr/local/cuda/bin/ncu}
out=${1:-results}
mkdir -p "$out"
metrics=sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sector_hit_rate.pct,launch__waves_per_multiprocessor
for m in 64 256 1024 4096; do
  "$ncu" --clock-control none --cache-control none --nvtx --nvtx-include "projection/" --metrics "$metrics" --csv --page raw python scripts/gemm.py "$m" > "$out/ncu-$m.csv" 2>&1
done
