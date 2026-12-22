#!/usr/bin/env bash
# Additional CPU sampling density check, separate from primary sessions.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
out=${1:?existing absolute output directory}
[[ "$out" =~ ^/[a-zA-Z0-9_./-]+$ && -s "$out/onB/SHA256SUMS" ]]
export PATH=/opt/sglang/bin:$PATH TRACE_DDP=3 DENSE_LIFETIME=1
port=26556
for name in denseB denseA; do
    bash ../../02.520-idle-collectives/scripts/launch.sh h 1 8 "${name: -1}" "$out/$name" "$port" "$PWD/bench.py"
    echo "completed $name"
    port=$((port+1))
    folder="$out/$name/private"
    nsys export --type=sqlite -o "$folder/trace.sqlite" "$folder/trace.nsys-rep" >"$folder/export.log" 2>&1
    echo "exported $name"
done
