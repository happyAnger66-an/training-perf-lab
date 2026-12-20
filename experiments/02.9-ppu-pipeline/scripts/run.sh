#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
source ../02.5-ppu-gemm/scripts/env.sh
export CUDA_VISIBLE_DEVICES=7
out=$1
mkdir "$out"
snapshot() {
    local ids
    ids=$(ppu-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$ids" ]] || { echo "Other compute processes present" >&2; exit 1; }
    ppu-smi --query-ppu=index,name,memory.used,utilization.ppu,power.limit --format=csv,noheader,nounits
}
snapshot > "$out/before.csv"
grep -Eq '^7, ZW-M890P, [0-9]+, 0,' "$out/before.csv"
head -1 "$PPU_HOME/VERSION.txt" > "$out/sdk.txt"
python3 -c 'import torch;print(torch.__version__)' >> "$out/sdk.txt"
nvcc --version > "$out/compiler.txt"
flags=(-arch=sm_90 -O3 -std=c++17 -I../02.3-cuda-gemm/scripts -I../02.8-ppu-shared/scripts)
head -1 "$PPU_HOME/release.yaml" >> "$out/sdk.txt"
case ${2:-main} in
    main) ;;
    async) flags+=(-DTRY_ASYNC) ;;
    extra) flags+=(-DTRY_ASYNC -DEXTRA) ;;
    matched) flags+=(-DTRY_ASYNC -DEXTRA -DMATCHED) ;;
    *) exit 2 ;;
esac
nvcc "${flags[@]}" scripts/bench.cu -o "$out/bench"
hgobjdump --dump-resource-usage=all "$out/bench" > "$out/static.txt"
# Keep static opcode counts per function, excluding addresses and operands.
hgobjdump --dump-isa "$out/bench" | awk -F '\t' '
/Disassembly of section/ {name=$NF; sub(/^.*kernel\./,"",name); sub(/:$/,"",name)}
name ~ /^_Z[0-9]+(staged|pingpong|bounded|control)/ && NF>=2 {print name, $2}
' | LC_ALL=C sort | uniq -c > "$out/opcodes.txt"
hgobjdump --dump-isa "$out/bench" | awk -F '\t' '
/Disassembly of section/ {name=$NF; sub(/^.*kernel\./,"",name); sub(/:$/,"",name)}
name ~ /^_Z[0-9]+(staged|pingpong|bounded|control)/ && $2 ~ /^(s.blksyn|tsm.ld|tsm.st|v.mma|vmem.ld|vmem.acp|s.wait|s.cbr|.*async)/ {print name, $2}
' > "$out/order.txt"
snapshot > "$out/pre-resource.csv"
timeout 60 "$out/bench" "$out/resources.csv"
cat "$out/resources.csv"
for seed in 42 43; do
    snapshot > "$out/pre-$seed.csv"
    timeout 240 "$out/bench" "$seed" "$out/run-$seed.jsonl"
    wc -l "$out/run-$seed.jsonl"
done
nvcc "${flags[@]}" -DTRACE_ONLY -shared -Xcompiler -fPIC scripts/bench.cu -o "$out/trace.so"
snapshot > "$out/pre-trace.csv"
timeout 180 python3 scripts/trace.py "$out" "${2:-main}"
snapshot > "$out/after.csv"
(cd "$out" && sha256sum *.csv *.jsonl *.txt > SHA256SUMS)
