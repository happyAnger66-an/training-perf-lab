#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out=${1:?pass a fresh output path}
mkdir "$out"
for trial in A B C D E F; do
    mkdir "$out/$trial"
    python3 -B -m torch.distributed.run --nnodes=1 --nproc-per-node=2 \
        --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
        scripts/bench.py "$out/$trial" "$trial" --cpu
    (cd "$out/$trial"; sha256sum rank-*.jsonl >SHA256SUMS)
done
