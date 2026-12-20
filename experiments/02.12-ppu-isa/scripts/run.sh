#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
if [[ ${3:-} == index ]]; then cd ../02.13-ppu-index; fi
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
flags+=(-DTRY_ASYNC -DEXTRA -I../02.9-ppu-pipeline/scripts)
harness=../02.10-ppu-stages/scripts
flags+=(-DISA_PROBE -Iscripts)
if [[ ${3:-} == index ]]; then flags+=(-DINDEX_TRANSFER -I../02.12-ppu-isa/scripts); fi
nvcc "${flags[@]}" $harness/bench.cu -o "$out/bench"
# Retain only device instructions, with relative offsets and operands.
hgobjdump --dump-isa "$out/bench" | awk -F '\t' '
/Disassembly of section/ {
    keep=($0 ~ /kernel\._Z(4ring|5probe)ILi/)
    if (keep) {sub(/^.*kernel\./,"");print "@"$0}
    next
}
keep && $1 ~ /^[ ]*[a-f0-9]+:/ && NF>1 {
    split($1,pc,":"); gsub(/ /,"",pc[1])
    print pc[1], $2, $3
}' | sed 's/[[:space:]]*$//' > "$out/isa.txt"
test -s "$out/isa.txt"
snapshot > "$out/pre-resource.csv"
timeout 60 "$out/bench" "$out/resources.csv"
cat "$out/resources.csv"
seeds=(42 43)
if [[ ${2:-} == repeat ]]; then seeds=(142 143); fi
for seed in "${seeds[@]}"; do
    snapshot > "$out/pre-$seed.csv"
    timeout 240 "$out/bench" "$seed" "$out/run-$seed.jsonl"
    wc -l "$out/run-$seed.jsonl"
done
nvcc "${flags[@]}" -DTRACE_ONLY -shared -Xcompiler -fPIC $harness/bench.cu -o "$out/trace.so"
snapshot > "$out/pre-trace.csv"
timeout 180 python3 $harness/trace.py "$out" isa
snapshot > "$out/after.csv"
(cd "$out" && sha256sum *.csv *.jsonl *.txt > SHA256SUMS)
