"""Fingerprint encoded instructions in the measured executable (hgobjdump --dump-isa)."""
import hashlib
import re
import sys

chunks = {}
current = None
for line in sys.stdin:
    if line.startswith("Disassembly of section"):
        match = re.search(r"\.text\.kernel\.(_Z6staged\w+):", line)
        current = match[1] if match else None
        if current:
            assert current not in chunks
            chunks[current] = bytearray()
    if current and re.match(r"^\s*[0-9a-f]+:", line):
        address, raw = line.split("\t", 1)[0].split(":", 1)
        assert int(address, 16) == len(chunks[current])
        chunks[current].extend(bytes.fromhex(raw))
assert len(chunks) in (6, 9)
print("symbol,bytes,sha256")
for name, code in chunks.items():
    assert len(code) > 0
    print(name, len(code), hashlib.sha256(code).hexdigest(), sep=",")
