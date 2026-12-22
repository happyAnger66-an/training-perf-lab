"""Sanitized single-node inventory, without IPs, names, bus IDs or device UUIDs."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import torch


def smi(*args):
    return subprocess.check_output(['nvidia-smi',*args],text=True,timeout=15).strip()


def inventory():
    hosts = [s.split() for s in Path('/etc/volcano/all.host').read_text().splitlines() if s.strip()]
    if hosts != [[socket.gethostname().split('.')[0], 'slots=8']]:
        raise ValueError('expected a single eight-slot allocation')
    if smi('--query-compute-apps=pid','--format=csv,noheader') or torch.cuda.device_count()!=8:
        raise ValueError('expected eight idle and visible GPUs')
    fields = 'index,name,compute_cap,driver_version,memory.total'
    rows = smi('--query-gpu='+fields,'--format=csv,noheader,nounits').splitlines()
    gpus = [dict(zip(fields.split(','),[v.strip() for v in r.split(',')],strict=True)) for r in rows]
    links = [line.split()[1:9] for line in smi('topo','-m').splitlines()
             if line.split() and line.split()[0] in {f'GPU{i}' for i in range(8)}]
    if len(gpus)!=8 or any(g['compute_cap']!='9.0' for g in gpus):
        raise ValueError('unexpected GPU inventory')
    return dict(utc=datetime.now(timezone.utc).isoformat(),nodes=1,slots=8,torch=torch.__version__,
                cuda=torch.version.cuda,nccl=torch.cuda.nccl.version(),gpus=gpus,links=links,
                cpus=len(os.sched_getaffinity(0)),
                numa_nodes=len(list(Path('/sys/devices/system/node').glob('node[0-9]*'))))


if __name__=='__main__':
    print(json.dumps(inventory(),indent=2))
