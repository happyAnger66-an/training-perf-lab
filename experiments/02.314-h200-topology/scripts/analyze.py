"""Verify the two archived snapshots and report link inventory, not throughput."""
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def summarize(node):
    devices = node["gpus"]
    gpus = {"GPU" + g["index"]: g for g in devices}
    ports = {p["label"]: p for p in node["ports"]}
    if not (len(gpus) == len(devices) == node["slots"] == 8
            and len(ports) == len(node["ports"]) == 8
            and len({(p["device"], p["port"]) for p in ports.values()}) == 8):
        raise ValueError("Expected eight GPUs and eight distinct single-port NICs")
    pairs = 0
    for a, b in combinations(gpus, 2):
        link = gpus[a]["links"][b]
        if link != gpus[b]["links"][a]:
            raise ValueError("Asymmetric GPU matrix")
        pairs += link == "NV18"
    mapping = {}
    for name, gpu in gpus.items():
        near = [n for n in ports if gpu["links"][n] == "PIX"]
        if len(near) != 1 or near[0] in mapping.values():
            raise ValueError("Expected a unique PIX neighbor per GPU")
        mapping[name] = near[0]
    active = [p for p in ports.values() if p["state"] == "4: ACTIVE"]
    rates = []
    for port in active:
        value, unit, *_ = port["rate"].split()
        if unit != "Gb/sec":
            raise ValueError("Unknown port rate units")
        rates.append(float(value))
    return dict(role=node["role"], gpus=len(gpus), nv18_pairs=pairs, active_ports=len(active),
                rated_GB_s=sum(rates)/8,
                pix=" ".join(f"{g}={ports[n]['device']}" for g, n in sorted(mapping.items())))


def rows(data):
    checks = {name: sha for sha, name in (line.split() for line in
              (data / "SHA256SUMS").read_text().splitlines())}
    result = []
    for role in ("master", "worker"):
        name = role + ".json"
        raw = (data/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != checks[name]:
            raise ValueError("Checksum mismatch")
        snapshot = json.loads(raw)
        if snapshot["role"] != role:
            raise ValueError("Role mismatch")
        result.append(summarize(snapshot))
    return result


def main(data, stream):
    summary = rows(data)
    writer = csv.DictWriter(stream, fieldnames=list(summary[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data", sys.stdout)
