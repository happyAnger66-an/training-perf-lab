#!/usr/bin/env bash
# Invoke on master in a shared experiments tree with an unused absolute path.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=${1:?new absolute output directory required}
port=${2:-25900}
[[ $out =~ ^/[a-zA-Z0-9_./-]+$ && $port =~ ^[0-9]+$ ]]
[[ $(hostname -s) == "$(awk 'NR==1{print $1}' /etc/volcano/all.host)" ]]
peer=$(awk 'NR==2{print $1}' /etc/volcano/all.host)
[[ $peer == "$(hostname -s | sed 's/-master-0$/-worker-0/')" ]]
mkdir "$out"
mkdir "$out/topology"
f="$(cd ../02.314-h200-topology/scripts && pwd)/collect.py"
/opt/sglang/bin/python3 "$f" master > "$out/topology/master.json"
ssh -o BatchMode=yes -o ConnectTimeout=8 "$peer" /opt/sglang/bin/python3 "$f" worker > "$out/topology/worker.json"
(cd "$out/topology"; sha256sum *.json >SHA256SUMS)
python3 -B scripts/analyze.py --preflight "$out"
for shape in 28 18; do
    for tag in baseA max4A max8A max16A max16B max8B max4B baseB; do
        echo "$shape$tag"
        bash ../02.521-h200-nccl-paths/scripts/launch.sh "$shape" "overlap-${tag%?}" "${tag: -1}" "$port" "$out/$shape$tag"
        port=$((port+1))
    done
done
