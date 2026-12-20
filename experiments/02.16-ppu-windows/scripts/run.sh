#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=$1
mkdir "$out"
common=../02.14-ppu-shapes/scripts/run.sh
bash "$common" "$out/a1" first window1
bash "$common" "$out/a16" first window16
bash "$common" "$out/b16" repeat window16
bash "$common" "$out/b1" repeat window1
for group in a16 b16 b1; do cmp "$out/a1/isa.txt" "$out/$group/isa.txt"; done
