"""Collect one role on a two-node Volcano allocation. No persistent device or host IDs."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import socket
import subprocess
import sys

import torch


def read(path):
    return Path(path).read_text().strip()


def smi(*args):
    out = subprocess.check_output(["nvidia-smi", *args], text=True, timeout=20)
    return re.sub(r"\x1b\[[0-9;]*m", "", out)


def snapshot(role):
    roles = {r: read("/etc/volcano/" + r + ".host").split(".")[0]
             for r in ("master", "worker")}
    slots = {host.split(".")[0]: int(count.split("=")[1]) for host, count in
             (line.split() for line in read("/etc/volcano/all.host").splitlines() if line)}
    if (len(set(roles.values())) != 2 or set(slots) != set(roles.values())
            or roles[role] != socket.gethostname().split(".")[0]):
        raise ValueError("Unexpected allocation or role")
    fields = "index,name,driver_version,compute_cap,memory.total,power.limit,utilization.gpu,memory.used"
    table = smi("--query-gpu=" + fields, "--format=csv,noheader,nounits")
    gpus = list(csv.DictReader(table.splitlines(), fieldnames=fields.split(","), skipinitialspace=True))
    if torch.cuda.device_count() != len(gpus):
        raise ValueError("CUDA visibility differs from nvidia-smi")
    topo = smi("topo", "-m")
    names = dict(re.findall(r"^\s*(NIC\d+):\s+(mlx5_\d+)\s*$", topo, re.M))
    columns = re.findall(r"(?:GPU|NIC)\d+", topo.splitlines()[0])
    if not names or set(columns) != set(names) | {"GPU"+g["index"] for g in gpus}:
        raise ValueError("Unsupported topology columns")
    for gpu in gpus:
        i = int(gpu["index"])
        gpu["sm"] = torch.cuda.get_device_properties(i).multi_processor_count
        row, = [s.split()[1:] for s in topo.splitlines() if s.startswith(f"GPU{i}\t") or s.startswith(f"GPU{i} ")]
        gpu["links"] = dict(zip(columns, row[:len(columns)], strict=True))
        gpu["cpu"], gpu["numa"] = row[len(columns):len(columns)+2]
    ports = []
    for label, dev in sorted(names.items()):
        device = Path("/sys/class/infiniband") / dev
        for port in sorted((device / "ports").iterdir()):
            ports.append(dict(label=label, device=dev, port=int(port.name),
                              numa=read(device / "device/numa_node"),
                              **{key: read(port / key) for key in ("state", "rate", "link_layer")}))
    return dict(utc=datetime.now(timezone.utc).isoformat(), role=role, slots=slots[roles[role]],
                torch=torch.__version__, cuda_build=torch.version.cuda, nccl=torch.cuda.nccl.version(),
                gpus=gpus, ports=ports)


if __name__ == "__main__":
    print(json.dumps(snapshot(sys.argv[1]), indent=2, sort_keys=True))
