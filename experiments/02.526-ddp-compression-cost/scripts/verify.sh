#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=${1:?absolute path of completed sweep}
[[ $out =~ ^/[a-zA-Z0-9_./-]+$ ]]
for t in A B C D E F; do test -f "$out/$t/SHA256SUMS"; done
mkdir "$out/validation"
port=26410
for t in A B; do
    bash ../02.520-idle-collectives/scripts/launch.sh h 2 8 "$t" "$out/validation/$t" "$port" "$PWD/scripts/verify.py"
    port=$((port+1))
done
