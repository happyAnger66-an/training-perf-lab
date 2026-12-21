"""Replay gradient aliases and the DDP diagnostic counters."""
from collections import Counter
from pathlib import Path
import json
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.509-ddp-first-sync/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,True)
    counts=Counter()
    for p in 'hp':
        for t in 'AB':
            for path in sorted((ROOT/'data'/p/('28'+t)).glob('rank-*.jsonl')):
                for r in map(json.loads,path.read_text().splitlines()):
                    if r['strategy']=='5':
                        continue
                    diag=r['diagnostic']
                    for i,j,sync,stores in diag['phases']:
                        if stores not in ([4*2**20]*16,[16*2**20,48*2**20]):
                            raise ValueError('unknown gradient storage layout')
                    counts[p,t,r['strategy'],diag['iterations']]+=1
    if sum(counts.values())!=5376:
        raise ValueError('missing split observations')
    LIB['LIB']['WRITE'](dest/'iterations.csv',[
        dict(p=p,trial=t,policy=s,delta=d,n=v) for (p,t,s,d),v in sorted(counts.items())])


if __name__=='__main__':
    main(ROOT/'reports')
