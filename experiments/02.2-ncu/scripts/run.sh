#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Choose one idle GPU index}"
out=${1:-results}
mkdir "$out"
python scripts/resources.py > "$out/resources.json"
python scripts/timing.py "$out"
python scripts/activity.py "$out"
