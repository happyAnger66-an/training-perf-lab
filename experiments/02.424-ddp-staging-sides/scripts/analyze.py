"""Validate the subset of rank-local host copies; keep transfer sizes constant."""
from pathlib import Path
from runpy import run_path
from statistics import median
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
R=run_path(str(ROOT.parent/'02.422-ddp-pinned-ring/scripts/analyze.py'))
LIB=R['LIB']
CASES={f'heavy_{mode}':('heavy','direct') for mode in
       ('loader','pin','cached','light','one','two','four','six','heavy','both')}


def active(mode):
    if mode=='both':
        return list(range(16))
    if mode=='light':
        return list(range(8,16))
    return list(range(dict(one=1,two=2,four=4,six=6,heavy=8).get(mode,0)))


def stats(r):
    mode=r['case'].split('_')[1]
    flag=r['rank'] in active(mode)
    R['validate'](r['trace'],'slot2' if flag else 'loader',r['rank'])
    return LIB['stats'](r if flag else dict(r,case='heavy_loader'))


def main(dest):
    result=LIB['replay'](dest,ROOT,424,CASES,stats)
    out=[]
    for p in 'hp':
        for t in 'AB':
            folder=ROOT/'data'/p/f'28{t}'
            sets=[[json.loads(l) for l in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
                  for rank in range(16)]
            for c in CASES:
                ranks=active(c.split('_')[1])
                if c.endswith('_pin'):
                    continue
                def wall(key,i):
                    return max(r['total'] for rows in sets for r in rows if r['case']==key and r['rep']==i)
                ratio=[wall(c,i)/wall('heavy_cached',i) for i in range(7)]
                work=[r['trace']['work']/12000 for rank in ranks if rank<8 for r in sets[rank] if r['case']==c]
                out.append(dict(platform=p,trial=t,case=c,senders=sum(i<8 for i in ranks),
                                receivers=sum(i>=8 for i in ranks),slowdown=median(ratio),
                                slower=sum(v>1 for v in ratio),sender_us=median(work) if work else 0))
    LIB['BASE']['write'](dest/'scaling.csv',out)
    return result


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
