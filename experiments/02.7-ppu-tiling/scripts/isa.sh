#!/usr/bin/env bash
# Run from this lesson on the measured executable, with a new output directory.
set -euo pipefail
cd "$(dirname "$0")/.."
source ../02.5-ppu-gemm/scripts/env.sh
mkdir "$2"
hgobjdump --dump-isa "$1/bench" |
  awk '/Disassembly of section/{x=($0 ~ /_Z5reuse/); if(x)print} x && /vmem\.(st|ld)/ && /%tid/{print}' > "$2/accesses.isa"
(cd "$2" && sha256sum accesses.isa > ISA.sha256)
