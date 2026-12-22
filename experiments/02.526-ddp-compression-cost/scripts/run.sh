#!/usr/bin/env bash
# Run on the Volcano master. All experiment files and output paths must be shared.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=${1:?new absolute output directory}
[[ $out =~ ^/[a-zA-Z0-9_./-]+$ ]]
mapfile -t hosts < <(awk '{print $1}' /etc/volcano/all.host)
[[ ${#hosts[@]} == 2 && ${hosts[0]} == "$(hostname -s)" ]]
[[ ${hosts[1]} == "${hosts[0]%-master-0}-worker-0" ]]
mkdir "$out"
mkdir "$out/topology"
collector="$(cd ../02.314-h200-topology/scripts && pwd)/collect.py"
/opt/sglang/bin/python3 "$collector" master >"$out/topology/master.json"
ssh -o BatchMode=yes -o ConnectTimeout=10 "${hosts[1]}" /opt/sglang/bin/python3 "$collector" worker >"$out/topology/worker.json"
(cd "$out/topology"; sha256sum *.json >SHA256SUMS)
port=26400
for t in A B C D E F; do
    bash ../02.520-idle-collectives/scripts/launch.sh h 2 8 "$t" "$out/$t" "$port" "$PWD/scripts/bench.py"
    port=$((port+1))
done
