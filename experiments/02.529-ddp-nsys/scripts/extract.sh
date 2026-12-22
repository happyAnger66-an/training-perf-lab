#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
out=${1:?absolute path to completed runs}
for name in onA onB liteB liteA; do
    python3 scripts/extract.py "$out/$name/private/trace.sqlite" "${name%?}" > "$out/$name.jsonl"
    python3 scripts/records.py "$out/$name/private/trace.sqlite" > "$out/$name.records.jsonl"
done
(cd "$out"; sha256sum onA.jsonl onB.jsonl liteA.jsonl liteB.jsonl > kernels.sha256)
(cd "$out"; sha256sum liteA.records.jsonl liteB.records.jsonl onA.records.jsonl onB.records.jsonl > records.sha256)
