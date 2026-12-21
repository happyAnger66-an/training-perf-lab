"""Recompute bucket counts and slowest-rank DDP timings with accuracy gates."""
import csv
from pathlib import Path
import sys
from runpy import run_path
from statistics import median, mean
import math
import json

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
CAPS=(1,4,8,16,25,64)


def check(row):
    if (not all(x>0 and x%4194304==0 for x in row['buckets'])
            or sum(row['buckets'])!=67108864 or len(row['us'])!=7
            or not all(math.isfinite(x) and x>0 for x in row['us'])
            or not 0 <= row['rel_l2'] < 1e-4 or not math.isfinite(row['initial'])
            or not 0<row['final']<row['initial']):
        raise ValueError("invalid DDP measurement")


def group(records):
    for row in records:
        check(row)
    shapes={tuple(row['buckets']) for row in records}
    if len(shapes)!=1:
        raise ValueError("inconsistent bucket layout")
    shape=shapes.pop()
    times=[max(xs) for xs in zip(*(r['us'] for r in records),strict=True)]
    return dict(buckets=len(shape),sizes_MiB='+'.join(str(v//1048576) for v in shape),
                step_us=median(times),worst_us=max(times),initial=mean(r['initial'] for r in records),
                final=mean(r['final'] for r in records),max_rel=f"{max(r['rel_l2'] for r in records):.5e}")


def process(folder,pl,nodes,trial):
    BASE['verify_state'](folder,pl,nodes,8)
    cases={(n,c):[] for n in (128,2048) for c in CAPS}
    for rank in range(nodes*8):
        seen=set()
        for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines():
            row=json.loads(line)
            k=row['batch'],row['cap']
            if (k in seen or (row['trial'],row['rank'],row['world'],row['seed'])!=
                    (trial,rank,nodes*8,42 if trial=='A' else 142)):
                raise ValueError("invalid rank or trial")
            seen.add(k)
            cases[k].append(row)
        if seen!=cases.keys():
            raise ValueError("missing case")
    result={}
    for (batch,cap),records in cases.items():
        result[batch,cap]=group(records)
    for (batch,cap),r in result.items():
        yield dict(platform=pl,nodes=nodes,trial=trial,batch=batch,cap=cap,**r,
                   vs25=result[batch,25]['step_us']/r['step_us'])


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    pairs=[]
    for pl in 'hp':
        for nodes in (1,2):
            cases={}
            for t in 'AB':
                for r in process(ROOT/'data'/pl/f'{nodes}8{t}',pl,nodes,t):
                    rows.append(r)
                    cases[r['batch'],r['cap'],t]=r
            for batch in (128,2048):
                for cap in CAPS:
                    a,b=[cases[batch,cap,t] for t in 'AB']
                    if a['sizes_MiB']!=b['sizes_MiB']:
                        raise ValueError("layout drift")
                    pairs.append(dict(platform=pl,nodes=nodes,batch=batch,cap=cap,
                                      buckets=a['buckets'],us_A=a['step_us'],us_B=b['step_us'],
                                      vs25_A=a['vs25'],vs25_B=b['vs25'],passed=int(min(a['vs25'],b['vs25'])>1.03)))
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
