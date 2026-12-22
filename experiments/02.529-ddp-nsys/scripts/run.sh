#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=${1:?new absolute path}
[[ $out =~ ^/[a-zA-Z0-9_./-]+$ ]]
export PATH=/opt/sglang/bin:$PATH
mkdir "$out"
mkdir "$out/topology"
python3 ../02.528-ddp-single-node/scripts/inventory.py > "$out/topology/host.json"
nsys --version > "$out/topology/version.txt"
(cd "$out/topology"; sha256sum host.json version.txt >SHA256SUMS)
port=26539
for name in offA onA onB offB; do
    export TRACE_DDP=0
    if [[ $name == on* ]]; then export TRACE_DDP=1; fi
    echo "starting $name"
    bash ../02.520-idle-collectives/scripts/launch.sh h 1 8 "${name: -1}" "$out/$name" "$port" "$PWD/scripts/bench.py"
    port=$((port+1))
    if [[ $TRACE_DDP == 1 ]]; then
        folder="$out/$name/private"
        nsys export --type=sqlite -o "$folder/trace.sqlite" "$folder/trace.nsys-rep" >"$folder/export.log" 2>&1
    fi
    echo "completed $name"
done
