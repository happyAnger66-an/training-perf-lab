#!/usr/bin/env bash
# From a single-node Volcano allocation. Use a fresh absolute output path.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=${1:?new absolute output path}
[[ $out =~ ^/[a-zA-Z0-9_./-]+$ ]]
export PATH=/opt/sglang/bin:$PATH
mkdir "$out"
mkdir "$out/topology"
python3 scripts/inventory.py > "$out/topology/host.json"
(cd "$out/topology"; sha256sum host.json > SHA256SUMS)
port=26528
for t in A B; do
    bash ../02.520-idle-collectives/scripts/launch.sh h 1 8 "$t" "$out/$t" "$port" "$PWD/scripts/bench.py"
    port=$((port+1))
done
python3 scripts/route.py "$out" > "$out/routes.csv"
