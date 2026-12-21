"""Keep only network backend names, not the original private logs."""
import sys
import re
from pathlib import Path

out = Path(sys.argv[1])
tokens = set()
for f in (out/"private").glob("*.log"):
    for line in f.open(errors="replace"):
        tokens.update(re.findall(r"(?:Using network |via NET/)(IB|Socket|OFI|AWS Libfabric|UCX)\b", line))
        if "via NET/" in line and "GDRDMA" in line:
            tokens.add("GDRDMA")
(out/"transport.txt").write_text(",".join(sorted(tokens)) + "\n" if tokens else "unverified\n")
