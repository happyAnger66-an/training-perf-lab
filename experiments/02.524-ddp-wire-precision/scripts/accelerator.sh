#!/usr/bin/env bash
# Shared experiments tree, run on master. Output path must not exist.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
platform=${1:?use h or p}
out=${2:?new absolute output path}
port=${3:-26000}
[[ $platform =~ ^[hp]$ && $out =~ ^/[a-zA-Z0-9_./-]+$ && $port =~ ^[0-9]+$ ]]
mkdir "$out"
for trial in A B C D E F; do
    bash ../02.520-idle-collectives/scripts/launch.sh "$platform" 2 8 "$trial" "$out/$trial" "$port" "$PWD/scripts/bench.py"
    port=$((port+1))
done
