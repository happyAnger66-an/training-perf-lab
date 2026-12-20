#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1
[[ "$out" =~ ^[a-zA-Z0-9_-]+$ ]]
if [[ $# == 3 ]]; then
    # Share the same PPU runtime paths as the communication tests.
    source scripts/env.sh
    python ../02.4-ppu-m890p/scripts/inventory.py > "$out/pre-$2.json"
    export NCCL_SOCKET_IFNAME=eth0 GLOO_SOCKET_IFNAME=eth0 VALIDATION_TRIAL=repeat
    program="$PWD/../02.4-ppu-m890p/scripts/validate.py"
    cd "$out"
    timeout 200 torchrun --nnodes=2 --node_rank="$2" --nproc_per_node=8 \
        --master_addr="$3" --master_port=29872 "$program"
    exit
fi
mkdir "$out"
mkdir "$out/data"
worker=$(awk '/worker-[0-9]/ {print $NF}' /etc/hosts |sort -u |head -1)
master=$(hostname -i |cut -d' ' -f1)
ssh -o BatchMode=yes -o ConnectTimeout=10 "$worker" \
    "cd '$PWD' && bash scripts/check16.sh $out 1 $master" </dev/null > "$out/1.log" 2>&1 &
pid=$!
rc=0
bash scripts/check16.sh "$out" 0 "$master" > "$out/0.log" 2>&1 || rc=1
wait "$pid" || rc=1
[[ $rc == 0 ]] || exit 1
(cd "$out" && sha256sum pre-*.json data/*.jsonl > SHA256SUMS)
