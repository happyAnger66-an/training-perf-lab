#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash ../02.14-ppu-shapes/scripts/run.sh "$1" "${2:-first}" grid
