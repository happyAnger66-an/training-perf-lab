#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
export PPU_HOME=/usr/local/PPU_SDK CUDA_HOME=/usr/local/PPU_SDK/CUDA_SDK
export LD_LIBRARY_PATH=/usr/local/PPU_SDK/lib:/usr/local/lib:/usr/local/pccl/nccl_wrapper/lib:/usr/local/pccl/lib:/usr/local/PPU_SDK/CUDA_SDK/lib64:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1
export PPU_SDK=$PPU_HOME PPU_PATH=$PPU_HOME CUDA_PATH=$CUDA_HOME CUDA_SDK=$CUDA_HOME PCCL_PATH=/usr/local/pccl NCCL_PATH=/usr/local/pccl/nccl_wrapper
job=$1; node=$2; master=$3
case $job in
comm8|comm32|check8|check32|repeat8|repeat32)
    if [[ "$job" == *8 ]]; then nodes=1; else nodes=4; fi
    python scripts/inventory.py > "logs/pre-$job-$node"
    export NCCL_SOCKET_IFNAME=eth0 GLOO_SOCKET_IFNAME=eth0
    script=collective
    if [[ $job == check* ]]; then script=validate; fi
    if [[ $job == repeat* ]]; then script=validate; export VALIDATION_TRIAL=repeat; fi
    timeout 300 torchrun --nnodes="$nodes" --node_rank="$node" --nproc_per_node=8 --master_addr="$master" --master_port=$((29760+nodes)) scripts/"$script".py ;;
steady) CUDA_VISIBLE_DEVICES=7 python scripts/sustain.py "$node" ;;
single)
    python scripts/inventory.py > data/inventory-$node.json
    CUDA_VISIBLE_DEVICES=7 python scripts/roofline.py data/single-$node.jsonl > logs/raw-$node.txt
    wc -l data/single-$node.jsonl ;;
esac
