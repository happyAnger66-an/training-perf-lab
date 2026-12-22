#!/usr/bin/env bash
# Usage: bash launch.sh PLATFORM NODES LOCAL_GPUS A_OR_B NEW_ABSOLUTE_OUT PORT [PY_SCRIPT]
set -euo pipefail
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
platform=$1 nodes=$2 cards=$3 trial=$4 out=$5 port=$6 script=${7:-$here/../../02.316-multinode/scripts/bench.py}
allowed_nodes='^2$'
trials='^[AB]$'
if [[ $script == */02.524-ddp-wire-precision/scripts/bench.py ]]; then
    trials='^[A-F]$'
    allowed_nodes='^(1|2|4|8|16)$'
elif [[ $script == */02.526-ddp-compression-cost/scripts/bench.py ]]; then
    trials='^[A-F]$'
elif [[ $script == */02.528-ddp-single-node/scripts/bench.py || $script == */02.529-ddp-nsys/scripts/bench.py || $script == */02.529-ddp-nsys/h200/bench.py ]]; then
    allowed_nodes='^1$'
    [[ $platform == h ]]
fi
[[ "$platform" =~ ^(h|p)$ && "$trial" =~ $trials && "$nodes" =~ $allowed_nodes && "$cards" =~ ^[1248]$ ]]
[[ "$out" =~ ^/[a-zA-Z0-9_./-]+$ && "$script" =~ ^/[a-zA-Z0-9_./-]+$ && -f "$script" && "$port" =~ ^[0-9]+$ ]]
mapfile -t peers < <(awk '{print $1}' /etc/volcano/all.host)
(( ${#peers[@]} >= nodes && cards == 8 ))
[[ ${peers[0]} =~ ^[a-zA-Z0-9.-]+-master-0$ ]]
for ((k=1;k<nodes;k++)); do
    [[ "${peers[k]}" == "${peers[0]%-master-0}-worker-$((k-1))" ]]
done
awk -v n="$nodes" 'NR<=n && $2!="slots=8"{exit 1}' /etc/volcano/all.host
if (( $# < 8 )); then
    [[ "$(hostname -s)" == "${peers[0]}" ]]
    exec 9>"$HOME/.training-perf-lab-nccl.lock"
    flock -w 130 9
    python3 "$here/../../02.316-multinode/scripts/check_port.py" "$port"
    mkdir "$out"
    date -u +%FT%TZ > "$out/start.txt"
    mkdir "$out/private"
    pids=()
    for ((j=nodes-1;j>=0;j--)); do
        args=("$platform" "$nodes" "$cards" "$trial" "$out" "$port" "$script" "$j")
        if ((j)); then
            ssh -o ConnectTimeout=7 -o BatchMode=yes "${peers[j]}" bash "$here/launch.sh" "${args[@]}" </dev/null >"$out/private/$j.log" 2>&1 &
        else
            bash "$here/launch.sh" "${args[@]}" </dev/null >"$out/private/$j.log" 2>&1 &
        fi
        pids+=($!)
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    if ((rc)); then echo "Incomplete run $trial $nodes x $cards"; exit 1; fi
    date -u +%FT%TZ > "$out/end.txt"
    python3 "$here/../../02.316-multinode/scripts/transport.py" "$out"
    (cd "$out"; sha256sum *.jsonl *.csv *.txt > SHA256SUMS)
    exit
fi
j=$8
[[ "$(hostname -s)" == "${peers[j]}" ]]
if ((j)); then
    exec 9>"$HOME/.training-perf-lab-nccl.lock"
    flock -w 45 9
fi
if [[ "$platform" == h ]]; then
    export PATH=/opt/sglang/bin:$PATH
    smi=nvidia-smi dev=gpu
    nvidia-smi topo -m | awk '/^GPU[0-7][[:space:]]/{n++; k=0; for(i=2;i<=9;i++)if($i=="NV18")k++; if(k!=7)exit 1} END{if(n!=8)exit 1}'
    export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH
    export NCCL_DEBUG_FILE="$out/private/n$j-%p.log"
else
    source ../../02.5-ppu-gemm/scripts/env.sh
    smi=ppu-smi dev=ppu
fi
snapshot() {
    local state=$out/$1-$j.csv apps
    apps=$("$smi" --query-compute-apps=pid --format=csv,noheader)
    if [[ -n "$apps" ]]; then echo "nonempty process list" >&2; exit 1; fi
    "$smi" --query-$dev=index,name,memory.used,utilization.$dev --format=csv,noheader,nounits > "$state"
    awk -F, -v kind="$platform" '$3+0>128 || $4+0!=0 || (kind=="p" && $2!~/ZW-M890P/) || (kind=="h" && $2!~/L20X|H200/) {exit 1} END {if(NR!=8)exit 1}' "$state"
}
# Wait until all participating nodes independently pass three consecutive idle checks.
for label in idle1 idle2 before; do
    snapshot "$label"
    printf '%s,0\n' "$label" >> "$out/process-count-$j.csv"
    if [[ "$label" != before ]]; then sleep 1; fi
done
touch "$out/private/ready-$j"
all_ready() {
    for ((k=0;k<nodes;k++)); do
        [[ -e "$out/private/ready-$k" ]] || return 1
    done
}
for i in $(seq 1 60); do
    all_ready && break
    sleep 1
done
all_ready
export OMP_NUM_THREADS=1 NCCL_SOCKET_IFNAME=eth0 GLOO_SOCKET_IFNAME=eth0
unset NCCL_ALGO NCCL_PROTO
profile=()
if [[ $script == */02.529-ddp-nsys/scripts/bench.py && ${TRACE_DDP:-0} =~ ^[12]$ ]]; then
    event_trace=true
    if [[ $TRACE_DDP == 2 ]]; then event_trace=false; fi
    profile=(nsys profile --trace=cuda,nvtx --cuda-event-trace="$event_trace" --sample=none
             --cpuctxsw=none --output="$out/private/trace")
elif [[ $script == */02.529-ddp-nsys/h200/bench.py && ${TRACE_DDP:-0} == 3 ]]; then
    period=4000000
    if [[ ${DENSE_LIFETIME:-0} == 1 ]]; then period=500000; fi
    profile=(nsys profile --trace=cuda,nvtx --cuda-event-trace=true --sample=process-tree
             --cpuctxsw=process-tree --backtrace=dwarf --samples-per-backtrace=1
             --sampling-period="$period" --output="$out/private/trace")
fi
timeout -k 8s 240s "${profile[@]}" python3 -m torch.distributed.run --nnodes="$nodes" --nproc_per_node="$cards" --node_rank="$j" --master_addr="${peers[0]}" --master_port="$port" "$script" "$out" "$trial"
sleep 4
snapshot after
printf 'after,0\n' >> "$out/process-count-$j.csv"
