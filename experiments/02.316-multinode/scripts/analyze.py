"""Validate complete independent rank groups; one median of rank maxima per case."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
OPS = ('all_reduce', 'all_gather', 'reduce_scatter', 'all_to_all')
SIZES = (1/256, 1/16, 1, 4, 16, 64, 256)


def verify(folder):
    entries = (folder/'SHA256SUMS').read_text().splitlines()
    files = set()
    for entry in entries:
        sha, name = entry.split()
        if Path(name).name != name or name in files or hashlib.sha256((folder/name).read_bytes()).hexdigest() != sha:
            raise ValueError(f'checksum or duplicate {name}')
        files.add(name)
    if files != {p.name for p in folder.iterdir() if p.is_file() and p.name!='SHA256SUMS'}:
        raise ValueError('unexpected file list')
    return files


def verify_state(folder, platform, nodes, cards):
    files = verify(folder)
    for label in ('before','after'):
        for j in range(nodes):
            rows = list(csv.reader((folder/f'{label}-{j}.csv').read_text().splitlines(),skipinitialspace=True))
            if len(rows) != 8 or any(int(x[0])!=i or x[1]!=('NVIDIA L20X' if platform=='h' else 'ZW-M890P')
                                      or float(x[2])>128 or float(x[3])>5 for i,x in enumerate(rows)):
                raise ValueError(f'check occupancy in {folder}')
    expected = {f'rank-{rank:02}.jsonl' for rank in range(nodes*cards)}
    if expected != {name for name in files if name.startswith('rank-')}:
        raise ValueError('missing ranks')
    return (folder/'transport.txt').read_text().strip()


def aggregate(samples):
    if any(len(xs)!=15 or any(not math.isfinite(t) or t<=0 for t in xs) for xs in samples):
        raise ValueError('bad window')
    times = sorted(max(window) for window in zip(*samples, strict=True))
    return median(times), times[13], times[-1]


def process(folder, platform, nodes, cards, trial):
    world = nodes*cards
    backend = verify_state(folder,platform,nodes,cards)
    versions = {(folder/f'sdk-{i*cards}.txt').read_text().strip() for i in range(nodes)}
    if len(versions)!=1:
        raise ValueError('inconsistent versions')
    samples = {(op,s):[] for op in OPS for s in SIZES}
    for rank in range(world):
        seen = set()
        for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines():
            row = json.loads(line)
            key = (row['case'],row['mib'])
            if (key not in samples or key in seen or row['world']!=world or row['rank']!=rank
                    or row['batch']!=(16 if row['mib']<=4 else 4)):
                raise ValueError('bad record')
            seen.add(key)
            samples[key].append(row['us'])
        if seen != samples.keys():
            raise ValueError('incomplete group')
    for (op,size), values in samples.items():
        us, p90, worst = aggregate(values)
        alg = size*2**20/us/1000
        yield dict(platform=platform,nodes=nodes,local=cards,world=world,trial=trial,op=op,
                   MiB=size,us=us,p90=p90,worst=worst,alg_GBs=alg,
                   bus_GBs=alg*(world-1)/world*(2 if op=='all_reduce' else 1),backend=backend)


def write(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        for r in rows:
            writer.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})


def replay(data,dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows = []
    for platform in ('h','p'):
        groups = ['21','22','24','28'] + (['18','48'] if platform=='p' else [])
        for cfg in groups:
            for trial in 'AB':
                if platform=="h" and trial=="B" and cfg in ("21","24","28") and not (data/platform/(cfg+trial)).exists():
                    continue
                rows.extend(process(data/platform/(cfg+trial),platform,int(cfg[0]),int(cfg[1]),trial))
    write(dest/'summary.csv',rows)
    write(dest/'large.csv',[r for r in rows if r['MiB']==256])


if __name__=='__main__':
    replay(ROOT/'data',Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
