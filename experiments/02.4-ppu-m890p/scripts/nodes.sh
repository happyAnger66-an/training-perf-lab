#!/usr/bin/env bash
# Run one job per node, using a shared working directory.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data logs
mapfile -t nodes < <(awk '/worker-[0-9]/ {print $NF}' /etc/hosts | sort -u)
[[ ${#nodes[@]} == 3 ]]
job=$1
[[ "$job" =~ ^(comm8|comm32|check8|check32|repeat8|repeat32|steady|single)$ ]] || exit 2
master=$(hostname -i | cut -d' ' -f1)
pids=()
for i in 0 1 2 3; do
    if [[ "$job" == *8 && "$i" != 0 ]]; then break; fi
    cmd="cd '$PWD' && export PATH=/usr/local/PPU_SDK/ppu-smi/bin:/usr/local/PPU_SDK/CUDA_SDK/bin:/usr/local/bin:\$PATH && bash scripts/job.sh $job $i $master"
    if [[ $i == 0 ]]; then
        bash -c "$cmd" >"logs/$job-$i" 2>&1 &
    else
        ssh -o BatchMode=yes -o ConnectTimeout=10 "${nodes[i-1]}" "$cmd" </dev/null >"logs/$job-$i" 2>&1 &
    fi
    pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
tail -n 4 logs/"$job"-*
exit "$rc"
