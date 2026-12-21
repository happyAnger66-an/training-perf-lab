#!/bin/bash
# Paired rerun after 8-rank automatic busbw exceeded the 450 GB/s reference.
set -euo pipefail
cd "$(dirname "$0")"
out=$1
mkdir "$out"
exec 9>"$HOME/.training-perf-lab-nccl.lock"
flock -n 9
export OMP_NUM_THREADS=1 NCCL_DEBUG=WARN
unset NCCL_ALGO NCCL_PROTO
for step in A-auto A-Ring B-Ring B-auto; do
  test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits > "$out/$step.csv"
  awk -F, '$2+0>100 || $3+0>5 {exit 1} END {if (NR!=8) exit 1}' "$out/$step.csv"
  echo "$step"
  (
    if [[ $step == *-Ring ]]; then export NCCL_ALGO=Ring; fi
    timeout -k 5s 100s python3 -m torch.distributed.run --standalone --nproc_per_node=8 check8.py "$out" "$step"
  )
  sleep 2
done
(cd "$out"; sha256sum *.csv *.jsonl > SHA256SUMS)
