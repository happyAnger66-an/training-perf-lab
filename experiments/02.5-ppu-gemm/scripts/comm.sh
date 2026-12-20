#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
source scripts/env.sh
out=$1
if [[ $# == 4 ]]; then
    nodes=$2
    node=$3
    python ../02.4-ppu-m890p/scripts/inventory.py > "$out/pre-$nodes-$node.json"
    export NCCL_SOCKET_IFNAME=eth0 GLOO_SOCKET_IFNAME=eth0
    timeout 240 torchrun --nnodes="$nodes" --node_rank="$node" --nproc_per_node=8 \
        --master_addr="$4" --master_port=$((29860+nodes)) scripts/collectives.py "$out"
    exit
fi
[[ "$out" =~ ^[a-zA-Z0-9_-]+$ ]]
mkdir "$out"
mapfile -t workers < <(awk '/worker-[0-9]/ {print $NF}' /etc/hosts | sort -u)
[[ ${#workers[@]} == 3 ]]
master=$(hostname -i | cut -d' ' -f1)
for nodes in 1 2 4; do
    pids=()
    for ((i=0; i<nodes; ++i)); do
        if [[ $i == 0 ]]; then
            bash scripts/comm.sh "$out" "$nodes" "$i" "$master" > "$out/$nodes-$i.log" 2>&1 &
        else
            ssh -o BatchMode=yes -o ConnectTimeout=10 "${workers[i-1]}" \
                "cd '$PWD' && bash scripts/comm.sh '$out' $nodes $i $master" \
                </dev/null > "$out/$nodes-$i.log" 2>&1 &
        fi
        pids+=($!)
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    [[ $rc == 0 ]] || exit 1
    echo "Completed $nodes nodes"
done
(cd "$out" && sha256sum pre-*.json comm-*.jsonl > SHA256SUMS)
