#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash ../02.12-ppu-isa/scripts/run.sh "$1" "${2:-first}" index
