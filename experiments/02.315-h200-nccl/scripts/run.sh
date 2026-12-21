#!/bin/bash
# Run on the assigned 8-GPU machine using a fresh output directory.
set -euo pipefail
cd "$(dirname "$0")"
out=$1
mkdir "$out"
exec 9>"$HOME/.training-perf-lab-nccl.lock"
flock -n 9
export OMP_NUM_THREADS=1 NCCL_DEBUG=WARN
unset NCCL_ALGO NCCL_PROTO
test -z "${CUDA_VISIBLE_DEVICES:-}" || test "$CUDA_VISIBLE_DEVICES" = "0,1,2,3,4,5,6,7"
snapshot() {
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.used,utilization.gpu,power.limit --format=csv,noheader,nounits > "$out/$1.csv"
    awk -F, '$3+0!=9 || $5+0>100 || $6+0>5 {exit 1} END {if (NR!=8) exit 1}' "$out/$1.csv"
}
snapshot before
nvidia-smi topo -m | awk '/^GPU[0-7][[:space:]]/{n++; k=0; for(i=2;i<=9;i++)if($i=="NV18")k++; if(k!=7)exit 1} END{if(n!=8)exit 1}'
python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.nccl.version()); assert torch.cuda.device_count()==8' > "$out/sdk.txt"
date -u +%FT%TZ > "$out/start.txt"
for trial in A B; do
  order="Ring 2 4 8"
  if [ "$trial" = B ]; then order="8 4 2 Ring"; fi
  for config in $order; do
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
    echo "$trial $config"
    (
      n=$config
      if [ "$config" = Ring ]; then export NCCL_ALGO=Ring; n=4; fi
      timeout -k 10s 140s python3 -m torch.distributed.run --standalone --nproc_per_node="$n" bench.py "$out" "$trial"
    )
    sleep 1
  done
done
date -u +%FT%TZ > "$out/end.txt"
sleep 3
snapshot after
(cd "$out"; sha256sum *.jsonl *.csv *.txt > SHA256SUMS)
