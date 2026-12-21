#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")"
export PATH=/opt/sglang/bin:$PATH OMP_NUM_THREADS=1
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,GRAPH,TUNING
unset NCCL_PROTO NCCL_ALGO
exec 9>"$HOME/.training-perf-lab-nccl.lock"
flock -w 120 9
s=$1
mkdir "$s"
for key in Aauto ARing ATree ANVLS BNVLS BTree BRing Bauto; do
    out=$s/$key
    mkdir "$out" "$out/private"
    echo "$key"
    snap() {
        apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
        test -z "$apps"
        nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits > "$out/$1-0.csv"
        awk -F, '$3+0>128 || $4+0>5 || $2!~/L20X|H200/{exit 1} END {if(NR!=8)exit 1}' "$out/$1-0.csv"
    }
    snap before
    export NCCL_DEBUG_FILE="$out/private/debug-%p.log"
    if [[ ${key:1} == auto ]]; then unset NCCL_ALGO; else export NCCL_ALGO=${key:1}; fi
    date -u +%FT%TZ > "$out/start.txt"
    if timeout -k 8s 120s python3 -m torch.distributed.run --standalone --nproc_per_node=8 bench.py "$out" "${key:0:1}" >"$out/private/run.log" 2>&1; then
        echo local >"$out/transport.txt"
        date -u +%FT%TZ > "$out/end.txt"
        sleep 4
        snap after
        (cd "$out" && sha256sum *.jsonl *.txt *.csv >SHA256SUMS)
    else
        echo "Failed $key"
        sleep 8
        snap after
    fi
done
