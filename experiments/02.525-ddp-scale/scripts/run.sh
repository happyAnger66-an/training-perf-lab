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
for n in 2 1; do
    bash ../02.524-ddp-wire-precision/scripts/accelerator.sh h "$out/n$n" "$((26300-100*n))" "$n"
done
