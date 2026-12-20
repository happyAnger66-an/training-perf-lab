#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source ../02.5-ppu-gemm/scripts/env.sh
# Inspect only the targeted device code in pre-existing builds. No launches.
for sample in measure replicate; do
    echo "#$sample"
    timeout 35 hgobjdump --dump-isa "${1:-data}/$sample/trace.so" | awk -F '\t' '
    /Disassembly of section/ {
        keep=($0 ~ /kernel\._Z10last_outerILi48ELi/)
        if (keep) {sub(/^.*kernel\./,"");print "@"$0}
        next
    }
    keep && $1 ~ /^[ ]*[a-f0-9]+:/ && NF>1 {
        split($1,pc,":"); gsub(/ /,"",pc[1])
        print pc[1], $2, $3
    }' | sed 's/[[:space:]]*$//'
done
