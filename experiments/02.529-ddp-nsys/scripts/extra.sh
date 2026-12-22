#!/usr/bin/env bash
# Retain CUDA API/kernel tracing but disable Nsight's device-side event tracing.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=${1:?existing completed output directory}
[[ $out =~ ^/[a-zA-Z0-9_./-]+$ && -f "$out/offB/SHA256SUMS" ]]
export PATH=/opt/sglang/bin:$PATH TRACE_DDP=2
port=26543
for t in B A; do
    name=lite$t
    echo "starting $name"
    bash ../02.520-idle-collectives/scripts/launch.sh h 1 8 "$t" "$out/$name" "$port" "$PWD/scripts/bench.py"
    port=$((port+1))
    folder="$out/$name/private"
    nsys export --type=sqlite -o "$folder/trace.sqlite" "$folder/trace.nsys-rep" >"$folder/export.log" 2>&1
    echo "completed $name"
done
