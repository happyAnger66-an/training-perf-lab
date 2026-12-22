#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
out=${1:?new absolute output directory}
[[ "$out" =~ ^/[a-zA-Z0-9_./-]+$ ]]
export PATH=/opt/sglang/bin:$PATH
mkdir "$out" "$out/topology"
python3 ../../02.528-ddp-single-node/scripts/inventory.py > "$out/topology/host.json"
nsys --version > "$out/topology/version.txt"
(cd "$out/topology"; sha256sum host.json version.txt >SHA256SUMS)
port=26552
for name in offA offB onA onB; do
    export TRACE_DDP=0
    if [[ $name == on* ]]; then export TRACE_DDP=3; fi
    echo "starting $name"
    bash ../../02.520-idle-collectives/scripts/launch.sh h 1 8 "${name: -1}" "$out/$name" "$port" "$PWD/bench.py"
    echo "completed $name"
    port=$((port+1))
    if [[ $TRACE_DDP == 3 ]]; then
        folder="$out/$name/private"
        nsys export --type=sqlite -o "$folder/trace.sqlite" "$folder/trace.nsys-rep" >"$folder/export.log" 2>&1
        echo "exported $name"
    fi
done
