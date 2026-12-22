#!/usr/bin/env bash
# From master, run bash scripts/launch.sh 28 base A PORT NEW_ABSOLUTE_OUT
set -euo pipefail
umask 077
ulimit -c 0
here=$(cd "$(dirname "$0")" && pwd)
lib="$here/../../02.316-multinode/scripts"
shape=$1 mode=$2 trial=$3 port=$4 out=$5
[[ $shape =~ ^(18|21|24|28)$ && $mode =~ ^(overlap-(base|max4|max8|max16)|base|diag|audit|h[1248]|q[1248]|c[012]|ring|tree|nvls|simple|ll|ll128|max[48]|min16)$ ]]
[[ $trial =~ ^[AB]$ && $port =~ ^[0-9]+$ && $out =~ ^/[a-zA-Z0-9_./-]+$ ]]
nodes=${shape:0:1}
cards=${shape:1:1}
mapfile -t peers < <(awk '{print $1}' /etc/volcano/all.host)
[[ ${#peers[@]} == 2 && ${peers[1]} == "${peers[0]%-master-0}-worker-0" ]]
j=${6:-0}
[[ $(hostname -s) == "${peers[j]}" ]]
exec 9>"$HOME/.training-perf-lab-nccl.lock"
flock -w 40 9
export PATH=/opt/sglang/bin:$PATH
if ((j==0)); then
    python3 "$lib/check_port.py" "$port"
    mkdir "$out"
    mkdir "$out/private"
    date -u +%FT%TZ > "$out/start.txt"
    if ((nodes==2)); then
        ssh -o BatchMode=yes -o ConnectTimeout=7 "${peers[1]}" bash "$here/launch.sh" "$@" 1 </dev/null >"$out/private/1.log" 2>&1 &
        worker=$!
    fi
fi
snapshot() {
    local state=$out/$1-$j.csv apps
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$apps" ]]
    nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader,nounits > "$state"
    awk -F, '$3+0>128 || $4+0!=0 || $2!~/L20X|H200/ {exit 1} END {if(NR!=8)exit 1}' "$state"
    printf '%s,0\n' "$1" >> "$out/process-count-$j.csv"
}
counters() {
    for nic in /sys/class/infiniband/mlx5_[0-7]; do
        d=$nic/ports/1/counters
        echo "${nic##*/},$(cat "$d/port_xmit_data" || echo NA),$(cat "$d/port_rcv_data" || echo NA)"
    done > "$out/$1-counters-$j.csv"
}
# Some container profiles advertise package metadata on internal SSH.
unset NCCL_VERSION
if [[ -n $(env | grep '^NCCL_' || true) ]] || [[ -s /etc/nccl.conf ]]; then
    echo "Review inherited NCCL settings before benchmarking" >&2
    exit 1
fi
export OMP_NUM_THREADS=1 NCCL_SOCKET_IFNAME=eth0 GLOO_SOCKET_IFNAME=eth0
entry="$lib/bench.py"
if [[ $mode == overlap-* ]]; then
    [[ $cards == 8 ]]
    entry="$here/../../02.319-communication-gemm/scripts/bench.py"
    mode=${mode#overlap-}
fi
[[ -f $entry ]]
case $mode in
    diag) export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,GRAPH,ENV NCCL_DEBUG_FILE="$out/private/n$j-%p.log" ;;
    h*) list="=mlx5_0:1"
        for ((k=1;k<${mode:1};k++)); do list+=",mlx5_$k:1"; done
        export NCCL_IB_HCA="$list" ;;
    q*) export NCCL_IB_QPS_PER_CONNECTION=${mode:1} ;;
    c*) export NCCL_CROSS_NIC=${mode:1} ;;
    ring|tree|nvls) export NCCL_ALGO=${mode^^} ;;
    simple|ll|ll128) export NCCL_PROTO=${mode^^} ;;
    max*) export NCCL_MAX_CTAS=${mode:3} ;;
    min*) export NCCL_MIN_CTAS=${mode:3} ;;
esac
env | grep '^NCCL_' | grep -v '^NCCL_DEBUG_FILE=' | sort > "$out/settings-$j.txt"
for label in idle1 idle2 before; do
    snapshot "$label"
    if [[ $label != before ]]; then sleep 1; fi
done
touch "$out/private/ready-$j"
if ((nodes==2)); then
    other=$out/private/ready-$((1-j))
    for i in {1..45}; do [[ -e $other ]] && break; sleep 1; done
    [[ -e $other ]]
fi
if [[ $mode == audit ]]; then entry="$here/audit.py"; fi
counters pre
timeout -k 8s 240s python3 -m torch.distributed.run --nnodes="$nodes" --nproc_per_node="$cards" --node_rank="$j" --master_addr="${peers[0]}" --master_port="$port" "$entry" "$out" "$trial" >"$out/private/torch-$j.log" 2>&1
counters post
sleep 4
snapshot after
if ((j==0)); then
    if ((nodes==2)); then wait "$worker"; fi
    date -u +%FT%TZ > "$out/end.txt"
    python3 "$lib/transport.py" "$out"
    (cd "$out"; sha256sum *.jsonl *.csv *.txt > SHA256SUMS)
    echo "Done $shape $mode $trial $(cat "$out/transport.txt")"
fi
