"""Aggregate whitelisted HCA indices from private NCCL transport messages."""
from pathlib import Path
import re
import sys
import csv

w = csv.writer(sys.stdout,lineterminator="\n")
w.writerow(["configuration","log_files","roce_candidates","gdr_paths","gdr_indices"])
for cfg in sys.argv[1:]:
    folder = Path(cfg)
    if not re.fullmatch(r"2[1248][AB]",folder.name) or not (folder/"SHA256SUMS").is_file():
        raise ValueError("incomplete or unknown group")
    files = list((folder/"private").glob("n*.log"))
    candidates, used = set(),set()
    paths = 0
    for source in files:
        for line in source.open(errors="replace"):
            if "NET/IB : Using" in line:
                candidates.update(re.findall(r"mlx5_(\d+):\d+/RoCE",line))
            if "via NET/IB" in line and "GDRDMA" in line:
                paths += 1
                used.update(re.findall(r"via NET/IB/(\d+)",line))
    w.writerow([folder.name,len(files)," ".join(sorted(candidates)),paths," ".join(sorted(used))])
