"""Replay every bucket callback against a per-step, per-microbatch schedule."""
from collections import defaultdict
import json
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.509-ddp-first-sync/scripts/analyze.py'))


def expected(s,steps):
    if s=='5':
        return []
    result=[]
    for i in range(steps):
        for j in range(2):
            if j==1 or s=='E' or (i==0 and s=='G'):
                result.extend([[i,j,0,48*2**18,False],[i,j,1,16*2**18,True]])
    return result


def main(dest):
    LIB['analyze'](ROOT,dest)
    counts=defaultdict(list)
    for p in 'hp':
        for t in 'AB':
            for rank in range(16):
                path=ROOT/'data'/p/('28'+t)/f'rank-{rank:02}.jsonl'
                for r in map(json.loads,path.read_text().splitlines()):
                    s=r['strategy']
                    if r['events']!=expected(s,r['steps']):
                        raise ValueError('callback schedule or payload mismatch')
                    if s!='5':
                        counts[p,t,s].append(r)
    audit=[]
    for (p,t,s),rows in sorted(counts.items()):
        if len(rows)!=336:
            raise ValueError('incomplete split matrix')
        v=rows[0]['events']
        audit.append(dict(p=p,trial=t,policy=s,records=len(rows),first=sum(x[0]==0 for x in v),
                          later=sum(x[0]==1 for x in v),calls=len(v),mib=sum(x[3] for x in v)/2**18,
                          max_native_ppm=max(r['rel'] for r in rows)*1e6,
                          max_full_ppm=max(r['full'] for r in rows)*1e6))
    LIB['LIB']['WRITE'](dest/'counts.csv',audit)


if __name__=='__main__':
    main(ROOT/'reports')
