#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p runs
out=$(mktemp -d runs/gemm-XXXXXXXX)/results.jsonl
echo "Writing $out" >&2
for m in 64 256 1024 4096; do
    python experiments/01-gemm/scripts/gemm.py --device cuda --dtype bfloat16 --m "$m" --k 4096 --n 4096
done | tee "$out"
