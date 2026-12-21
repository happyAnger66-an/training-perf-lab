#!/usr/bin/env bash
# One bounded health observation per interval, only inside the assigned job.
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
out=$1 end=$2 allocation=$3
export PATH=/opt/sglang/bin:$PATH OMP_NUM_THREADS=1
if [[ ${4:-} == worker ]]; then
    test "$(hostname -s)" = "$allocation-worker-0"
    exec 8>"$HOME/.training-perf-lab-nccl.lock"
    flock -n 8 || exit 0
    test ! -e "$out/stop" && (( $(date +%s)+90 < end )) || exit 0
    timeout -k 5s 70s python3 health.py "$out/worker.jsonl"
    exit
fi
exec 7>"$out/observer.lock"
flock -n 7 || exit 0
while (( $(date +%s)+100 < end )) && [[ ! -e "$out/stop" ]]; do
    test "$(hostname -s)" = "$allocation-master-0"
    worker=$(cat /etc/volcano/worker.host)
    test "$worker" = "$allocation-worker-0"
    (
        exec 9>"$HOME/.training-perf-lab-nccl.lock"
        if flock -n 9; then
            timeout -k 5s 85s ssh -o BatchMode=yes -o ConnectTimeout=6 "$worker" bash "$here/health.sh" "$out" "$end" "$allocation" worker </dev/null &
            peer=$!
            timeout -k 5s 70s python3 health.py "$out/master.jsonl" || echo "master check failed"
            wait "$peer" || echo "worker check failed"
            sleep 6
        else
            echo "$(date -u +%FT%TZ) occupied" >> "$out/status.txt"
        fi
    )
    for i in {1..30}; do
        [[ ! -e "$out/stop" ]] && (( $(date +%s) < end )) || exit 0
        sleep 10
    done
done
